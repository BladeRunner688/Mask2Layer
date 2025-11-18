import os
import torch
from typing import TYPE_CHECKING, Literal
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn.functional as F
from uno.dataset.uno import FluxPairedDatasetV3
from uno.flux.sampling import (
    get_schedule, prepare_fg_bg_multi_cond, denoise_two_stream,
    tokens_to_latent, pack_tokens_from_latent
)
from uno.flux.util import load_ae, load_clip, load_flow_model, load_t5, set_lora

if TYPE_CHECKING:
    from uno.flux.model_v2 import Flux
    from uno.flux.modules.conditioner import HFEmbedder

from uno.flux.modules.autoencoder import AutoEncoder as BaseAE
from uno.flux.modules.autoencoder import RGBATransparencyVAE, RGBATransparencyVAEConfig


def get_models(name: str, device):
    """加载基础模型"""
    t5 = load_t5(device, max_length=512)
    clip = load_clip(device)
    model = load_flow_model(name, device=device)
    vae = load_ae(name, device=device)
    return model, vae, t5, clip


def _latest_ckpt_dir(root: str) -> str | None:
    """返回 root 内最新的 checkpoint-XXXX 目录路径；若无子目录则返回 root 本身。"""
    if not os.path.isdir(root):
        return None
    dirs = [d for d in os.listdir(root) if d.startswith("checkpoint-")]
    if not dirs:
        return root
    dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
    return os.path.join(root, dirs[-1])


def _pick_safetensors(path: str) -> str | None:
    """给一个目录或文件,返回应加载的 .safetensors 路径。"""
    if os.path.isfile(path) and path.endswith(".safetensors"):
        return path
    if not os.path.isdir(path):
        return None
    cand = os.path.join(path, "rgba_vae.safetensors")
    if os.path.isfile(cand):
        return cand
    sts = [os.path.join(path, f) for f in os.listdir(path) if f.endswith(".safetensors")]
    if not sts:
        return None
    for f in sts:
        if "rgba" in os.path.basename(f).lower():
            return f
    return sts[0]


def load_rgba_vae_from_local(
    base_ae: BaseAE,
    device: torch.device,
    root_dir: str = "rgba_vae_logs/checkpoint-90000",
    lambda_offset: float = 1e2,
    std_mode: str = "channel",
    offset_base_ch: int = 64,
    offset_num_down: int = 4,
    recon_feat_ch: int = 64,
) -> RGBATransparencyVAE:
    """加载 RGBA VAE 模型"""
    ckpt_root = _latest_ckpt_dir(root_dir) or root_dir
    import json
    meta_path = os.path.join(ckpt_root, "meta.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
            lambda_offset = meta.get("lambda_offset", lambda_offset)
            std_mode = meta.get("std_mode", std_mode)
            offset_base_ch = meta.get("offset_base_ch", offset_base_ch)
            offset_num_down = meta.get("offset_num_down", offset_num_down)
            recon_feat_ch = meta.get("recon_feat_ch", recon_feat_ch)
            print(f"[RGBA-VAE] 从meta.json读取配置: lambda_offset={lambda_offset}, std_mode={std_mode}, "
                  f"offset_base_ch={offset_base_ch}, offset_num_down={offset_num_down}, recon_feat_ch={recon_feat_ch}")
        except Exception as e:
            print(f"[RGBA-VAE] 无法读取meta.json，使用默认配置: {e}")
    else:
        print(f"[RGBA-VAE] 未找到meta.json，使用传入的配置参数")

    cfg = RGBATransparencyVAEConfig(
        z_channels=base_ae.decoder.z_shape[1],
        lambda_offset=lambda_offset,
        std_mode=std_mode,
        offset_base_ch=offset_base_ch,
        offset_num_down=offset_num_down,
        recon_feat_ch=recon_feat_ch,
    )
    rgba_ae = RGBATransparencyVAE(base_ae=base_ae, cfg=cfg).to(device)
    weight_path = _pick_safetensors(ckpt_root)
    if weight_path is None or not os.path.isfile(weight_path):
        raise FileNotFoundError(f"[RGBA-VAE] 未找到权重文件：{root_dir}")
    state = load_file(weight_path, device=str(device))
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = rgba_ae.load_state_dict(state, strict=False)
    print(f"[RGBA-VAE] load from {weight_path}\n  missing={len(missing)}, unexpected={len(unexpected)}")
    rgba_ae.requires_grad_(False)
    rgba_ae.eval()
    return rgba_ae


def load_lora_weights(
    model: "Flux",
    checkpoint_path: str,
    device: torch.device,
) -> "Flux":
    """加载 LoRA 权重到模型"""
    print(f"[LoRA] Loading weights from {checkpoint_path}")

    if os.path.isdir(checkpoint_path):
        ckpt_dir = _latest_ckpt_dir(checkpoint_path)
        if ckpt_dir is None:
            raise FileNotFoundError(f"No checkpoint found in {checkpoint_path}")

        ema_path = os.path.join(ckpt_dir, "dit_lora_ema.safetensors")
        normal_path = os.path.join(ckpt_dir, "dit_lora.safetensors")

        if os.path.exists(ema_path):
            weight_path = ema_path
            print(f"[LoRA] Loading EMA weights")
        elif os.path.exists(normal_path):
            weight_path = normal_path
            print(f"[LoRA] Loading normal weights")
        else:
            raise FileNotFoundError(f"No dit_lora weights found in {ckpt_dir}")
    else:
        weight_path = checkpoint_path

    lora_state = load_file(weight_path, device=str(device))

 
    model_state = model.state_dict()
    lora_keys = set(lora_state.keys())
    model_keys = set(model_state.keys())

    unexpected = lora_keys - model_keys

    loaded = lora_keys & model_keys


    model_dtype = next(model.parameters()).dtype
    lora_state_converted = {}
    for k, v in lora_state.items():
        if k in model_keys:
            lora_state_converted[k] = v.to(dtype=model_dtype)
        else:
            lora_state_converted[k] = v

    model.load_state_dict(lora_state_converted, strict=False)

    print(f"[LoRA] Loaded from {weight_path}")
    print(f"  ✓ Successfully loaded {len(loaded)} LoRA parameters (dtype: {model_dtype})")
    if len(unexpected) > 0:
        print(f"  ⚠ Unexpected keys: {len(unexpected)}")

    return model


@torch.no_grad()
def inference_rgba(
    batch: dict,
    model: "Flux",
    t5: "HFEmbedder", clip: "HFEmbedder",
    base_ae: BaseAE, rgba_ae: RGBATransparencyVAE,
    device: torch.device,
    num_steps: int = 50,
    pe: Literal["d", "h", "w", "o"] = "d",
    guidance: float = 4.0,
    start_mode: Literal["noise", "recon", "recon_fewsteps"] = "recon",
    t_ratio: float = 0.35,
    recon_steps: int = 1,
    noise_scale: float = 1.0,
    seed: int | None = 0,
    mixed_precision: str = "bf16",
):
    model.eval()
    t5.eval()
    clip.eval()

    compute_dtype = {
        "bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32
    }.get(mixed_precision, torch.float32)

    def cast(x):
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            return x.to(device=device, dtype=compute_dtype)
        if isinstance(x, (tuple, list)):
            return type(x)(t.to(device=device, dtype=compute_dtype) for t in x)
        return x

    def cast_ids(x):
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            return x.to(device=device, dtype=torch.long)
        if isinstance(x, (tuple, list)):
            return type(x)(t.to(device=device, dtype=torch.long) for t in x)
        return x

    g = torch.Generator(device=device) if seed is not None else None
    if g is not None:
        g.manual_seed(seed)

    img = batch["img"].to(device, torch.float32)
    fg_mask_list = [m.to(device, torch.float32) for m in batch["fg_masks"]]
    prompts = batch["txt"]
    fg_rgba = batch["fg_imgs"][0].to(device, torch.float32)

    z_obs = base_ae.encode(img)
    vae_dtype = next(base_ae.parameters()).dtype
    B, _, H_lat, W_lat = z_obs.shape

    if len(fg_mask_list) == 0:
        m_lat = torch.zeros((B, 1, H_lat, W_lat), device=device, dtype=z_obs.dtype)
    else:
        ms = [torch.nn.functional.interpolate(m, size=(H_lat, W_lat), mode="bilinear", align_corners=False)
              for m in fg_mask_list]
        m_lat = torch.clamp(torch.max(torch.stack(ms, 0), 0).values, 0, 1).to(z_obs.dtype)

    if start_mode == "noise":
        z_bg0 = torch.randn_like(z_obs)
        z_fg0 = torch.randn_like(z_obs)

        image_tokens = (H_lat * W_lat) // 4
        timesteps = torch.as_tensor(get_schedule(num_steps, image_tokens, shift=True), device=device)
        if timesteps[0] < timesteps[-1]:
            timesteps = timesteps.flip(0)

        fg_mask_z_list = [base_ae.encode(m.repeat(1, 3, 1, 1)) for m in fg_mask_list]
        pack = prepare_fg_bg_multi_cond(
            t5=t5, clip=clip,
            z_bg=torch.zeros_like(z_bg0), z_fg=torch.zeros_like(z_fg0),
            prompt=prompts, cond_img_z=z_obs, fg_mask_z_list=fg_mask_z_list, pe=pe
        )

        bg_tok, bg_ids = pack_tokens_from_latent(z_bg0)
        fg_tok, fg_ids = pack_tokens_from_latent(z_fg0)
        pack["bg"], pack["bg_ids"] = bg_tok, bg_ids
        pack["fg"], pack["fg_ids"] = fg_tok, fg_ids

        for k in ("bg", "fg", "txt", "vec", "cond_img", "fg_mask"):
            pack[k] = cast(pack[k])
        for k in ("bg_ids", "fg_ids", "txt_ids", "cond_img_ids", "fg_mask_ids"):
            pack[k] = cast_ids(pack[k])

        bg_tok_hat, fg_tok_hat = denoise_two_stream(
            model,
            pack["bg"], pack["bg_ids"],
            pack["fg"], pack["fg_ids"],
            pack["txt"], pack["txt_ids"], pack["vec"],
            pack["cond_img"], pack["cond_img_ids"],
            pack["fg_mask"], pack["fg_mask_ids"],
            timesteps=timesteps, guidance=guidance
        )

    else:
        z_fg_prior = m_lat * z_obs
        z_bg_prior = (1 - m_lat) * z_obs

        sched = torch.as_tensor(get_schedule(999, (H_lat * W_lat) // 4, shift=True), device=device)
        idx = int(round((len(sched) - 1) * float(t_ratio)))
        t_val = sched[idx]
        t_b = t_val.view(1).repeat(B).to(device=device, dtype=compute_dtype)
        t_b4 = t_b[:, None, None, None].to(z_obs.dtype)

        eps_fg = torch.randn_like(z_fg_prior) * noise_scale
        eps_bg = torch.randn_like(z_bg_prior) * noise_scale
        zt_fg = (1 - t_b4) * z_fg_prior + t_b4 * eps_fg
        zt_bg = (1 - t_b4) * z_bg_prior + t_b4 * eps_bg

        fg_mask_z_list = [base_ae.encode(m.repeat(1, 3, 1, 1)) for m in fg_mask_list]
        pack = prepare_fg_bg_multi_cond(
            t5=t5, clip=clip,
            z_bg=torch.zeros_like(zt_bg), z_fg=torch.zeros_like(zt_fg),
            prompt=prompts, cond_img_z=z_obs, fg_mask_z_list=fg_mask_z_list, pe=pe
        )
        bg_tok, bg_ids = pack_tokens_from_latent(zt_bg)
        fg_tok, fg_ids = pack_tokens_from_latent(zt_fg)
        pack["bg"], pack["bg_ids"] = bg_tok, bg_ids
        pack["fg"], pack["fg_ids"] = fg_tok, fg_ids

        for k in ("bg", "fg", "txt", "vec", "cond_img", "fg_mask"):
            pack[k] = cast(pack[k])
        for k in ("bg_ids", "fg_ids", "txt_ids", "cond_img_ids", "fg_mask_ids"):
            pack[k] = cast_ids(pack[k])

        if start_mode == "recon":
            guidance_vec = torch.full((B,), 1.0, device=device, dtype=compute_dtype)
            bg_pred_tok, fg_pred_tok = model(
                bg=pack["bg"], bg_ids=pack["bg_ids"],
                fg=pack["fg"], fg_ids=pack["fg_ids"],
                txt=pack["txt"], txt_ids=pack["txt_ids"],
                y=pack["vec"], timesteps=t_b, guidance=guidance_vec,
                cond_img=pack["cond_img"], cond_img_ids=pack["cond_img_ids"],
                fg_mask=pack["fg_mask"], fg_mask_ids=pack["fg_mask_ids"],
            )
            v_bg = tokens_to_latent(bg_pred_tok.float(), H_lat, W_lat)
            v_fg = tokens_to_latent(fg_pred_tok.float(), H_lat, W_lat)
            x1_bg_hat = zt_bg - t_b4 * v_bg
            x1_fg_hat = zt_fg - t_b4 * v_fg

        else: 
            timesteps_full = torch.as_tensor(get_schedule(num_steps, (H_lat * W_lat) // 4, shift=True), device=device)
            if timesteps_full[0] < timesteps_full[-1]:
                timesteps_full = timesteps_full.flip(0)

            start_idx = int((timesteps_full - t_val).abs().argmin().item())
            t_trunc = timesteps_full[start_idx: start_idx + max(1, recon_steps)]

            pack["bg"], pack["bg_ids"] = pack_tokens_from_latent(zt_bg)
            pack["fg"], pack["fg_ids"] = pack_tokens_from_latent(zt_fg)
            for k in ("bg", "fg"):
                pack[k] = cast(pack[k])

            bg_pred_tok, fg_pred_tok = denoise_two_stream(
                model,
                pack["bg"], pack["bg_ids"],
                pack["fg"], pack["fg_ids"],
                pack["txt"], pack["txt_ids"], pack["vec"],
                pack["cond_img"], pack["cond_img_ids"],
                pack["fg_mask"], pack["fg_mask_ids"],
                timesteps=t_trunc, guidance=1.0
            )
            x1_bg_hat = tokens_to_latent(bg_pred_tok.float(), H_lat, W_lat)
            x1_fg_hat = tokens_to_latent(fg_pred_tok.float(), H_lat, W_lat)

        bg_tok_hat, fg_tok_hat = pack_tokens_from_latent(x1_bg_hat), pack_tokens_from_latent(x1_fg_hat)


    if isinstance(bg_tok_hat, tuple):
        bg_tok_hat = bg_tok_hat[0]
        fg_tok_hat = fg_tok_hat[0]

    z_bg_hat = tokens_to_latent(bg_tok_hat.float(), H_lat, W_lat)
    z_fg_hat = tokens_to_latent(fg_tok_hat.float(), H_lat, W_lat)

    bg_rgb_hat = base_ae.decode(z_bg_hat.to(vae_dtype))
    hat_I_fg_hat = base_ae.decode(z_fg_hat.to(vae_dtype))
    fg_rgba_hat = rgba_ae.rgba_decoder(hat_I_fg_hat, z_fg_hat.to(vae_dtype))

    alpha_hat = fg_rgba_hat[:, 3:4].clamp(0, 1)
    comp_hat = alpha_hat * fg_rgba_hat[:, :3] + (1 - alpha_hat) * bg_rgb_hat

    return {
        "bg_rgb_hat": bg_rgb_hat,
        "fg_rgba_hat": fg_rgba_hat,
        "comp_hat": comp_hat,
        "bg_rgb_gt": batch.get("bg", img).to(vae_dtype),
        "fg_rgba_gt": fg_rgba.to(vae_dtype),
        "img_rgb_gt": img.to(vae_dtype),
        "prompt": prompts,
    }


@torch.no_grad()
def inference_rgba_img2img(
    batch: dict,
    model: "Flux",
    t5: "HFEmbedder", clip: "HFEmbedder",
    base_ae: BaseAE, rgba_ae: RGBATransparencyVAE,
    device: torch.device,
    num_steps: int = 25,
    pe: Literal["d","h","w","o"] = "d",
    guidance: float = 4.0,
    start_mode: Literal["noise","recon","recon_fewsteps"] = "recon",
    t_ratio: float = 0.35,
    recon_steps: int = 1,
    noise_scale: float = 1.0,
    seed: int | None = 0,
    mixed_precision: str = "bf16",
):

    compute_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "no"  : torch.float32,
    }.get(mixed_precision, torch.float32)

    try:
        vae_dtype = next(base_ae.parameters()).dtype
    except:
        vae_dtype = torch.float32

    g = torch.Generator(device=device) if seed is not None else None
    if g is not None:
        g.manual_seed(seed)

  
    img          = batch["img"].to(device, torch.float32)
    bg           = batch["bg"].to(device, torch.float32)
    fg_rgba_gt   = batch["fg_imgs"][0].to(device, torch.float32)
    fg_mask_list = [m.to(device, torch.float32) for m in batch["fg_masks"]]
    prompts      = batch["txt"]

    fg_rgb, fg_alpha = fg_rgba_gt[:, :3], fg_rgba_gt[:, 3:4]

    cond_img_z = base_ae.encode(img)      
    z_bg       = base_ae.encode(bg)      
    _, fg_inter = rgba_ae(fg_rgb, fg_alpha, return_intermediates=True)
    z_fg       = fg_inter["x_a"].to(device) 

    B, C_lat, H_lat, W_lat = z_bg.shape

  
    fg_mask_z_list = []
    for m in fg_mask_list:
        m3 = m.repeat(1, 3, 1, 1).to(device)
        fg_mask_z_list.append(base_ae.encode(m3))

    sched = torch.as_tensor(
        get_schedule(999, (H_lat * W_lat) // 4, shift=True),
        device=device
    )


    if start_mode == "noise":
        z_bg_init = torch.randn_like(z_bg)
        z_fg_init = torch.randn_like(z_fg)

        timesteps = torch.as_tensor(
            get_schedule(num_steps, (H_lat * W_lat) // 4, shift=True),
            device=device
        )
        if timesteps[0] < timesteps[-1]:
            timesteps = timesteps.flip(0)

        pack = prepare_fg_bg_multi_cond(
            t5=t5, clip=clip,
            z_bg=torch.zeros_like(z_bg_init),
            z_fg=torch.zeros_like(z_fg_init),
            prompt=prompts,
            cond_img_z=cond_img_z,
            fg_mask_z_list=fg_mask_z_list,
            pe=pe
        )

        bg_tok, bg_ids = pack_tokens_from_latent(z_bg_init)
        fg_tok, fg_ids = pack_tokens_from_latent(z_fg_init)
        pack["bg"], pack["bg_ids"] = bg_tok, bg_ids
        pack["fg"], pack["fg_ids"] = fg_tok, fg_ids

        def cast(x):
            if x is None: return None
            if isinstance(x, torch.Tensor):
                return x.to(device=device, dtype=compute_dtype)
            if isinstance(x, (tuple, list)):
                return type(x)(t.to(device=device, dtype=compute_dtype) for t in x)
            return x

        def cast_ids(x):
            if x is None: return None
            if isinstance(x, torch.Tensor):
                return x.to(device=device, dtype=torch.long)
            if isinstance(x, (tuple, list)):
                return type(x)(t.to(device=device, dtype=torch.long) for t in x)
            return x

        for k in ("bg","fg","txt","vec","cond_img","fg_mask"):   pack[k] = cast(pack[k])
        for k in ("bg_ids","fg_ids","txt_ids","cond_img_ids","fg_mask_ids"):
            pack[k] = cast_ids(pack[k])

        bg_tok_hat, fg_tok_hat = denoise_two_stream(
            model,
            pack["bg"], pack["bg_ids"],
            pack["fg"], pack["fg_ids"],
            pack["txt"], pack["txt_ids"], pack["vec"],
            pack["cond_img"], pack["cond_img_ids"],
            pack["fg_mask"], pack["fg_mask_ids"],
            timesteps=timesteps,
            guidance=guidance,
        )

        x1_bg_hat = tokens_to_latent(bg_tok_hat.float(), H_lat, W_lat)
        x1_fg_hat = tokens_to_latent(fg_tok_hat.float(), H_lat, W_lat)


    else:
        idx = int(round((len(sched)-1) * t_ratio))
        idx = max(0, min(idx, len(sched)-1))
        t_val = sched[idx]            
        t     = t_val.expand(B).to(device)

        t_b4 = t[:,None,None,None].to(z_bg.dtype)

        eps_bg = torch.randn_like(z_bg) * noise_scale
        eps_fg = torch.randn_like(z_fg) * noise_scale

        z_t_bg = (1 - t_b4)*z_bg + t_b4 * eps_bg
        z_t_fg = (1 - t_b4)*z_fg + t_b4 * eps_fg

        pack = prepare_fg_bg_multi_cond(
            t5=t5, clip=clip,
            z_bg=torch.zeros_like(z_bg),
            z_fg=torch.zeros_like(z_fg),
            prompt=prompts,
            cond_img_z=cond_img_z,
            fg_mask_z_list=fg_mask_z_list,
            pe=pe
        )

        bg_tok, bg_ids = pack_tokens_from_latent(z_t_bg)
        fg_tok, fg_ids = pack_tokens_from_latent(z_t_fg)
        pack["bg"], pack["bg_ids"] = bg_tok, bg_ids
        pack["fg"], pack["fg_ids"] = fg_tok, fg_ids

        def cast(x):
            if x is None: return None
            if isinstance(x, torch.Tensor):
                return x.to(device=device, dtype=compute_dtype)
            if isinstance(x, (tuple, list)):
                return type(x)(t.to(device=device, dtype=compute_dtype) for t in x)
            return x
        
        def cast_ids(x):
            if x is None: return None
            if isinstance(x, torch.Tensor):
                return x.to(device=device, dtype=torch.long)
            if isinstance(x, (tuple, list)):
                return type(x)(t.to(device=device, dtype=torch.long) for t in x)
            return x

        for k in ("bg","fg","txt","vec","cond_img","fg_mask"):   pack[k] = cast(pack[k])
        for k in ("bg_ids","fg_ids","txt_ids","cond_img_ids","fg_mask_ids"):
            pack[k] = cast_ids(pack[k])

        if start_mode == "recon":
            guidance_vec = torch.ones((B,), device=device, dtype=compute_dtype)

            bg_pred_tok, fg_pred_tok = model(
                bg  = pack["bg"],
                bg_ids = pack["bg_ids"],
                fg  = pack["fg"],
                fg_ids = pack["fg_ids"],
                txt = pack["txt"],
                txt_ids = pack["txt_ids"],
                y   = pack["vec"],
                timesteps = t.to(compute_dtype),
                guidance  = guidance_vec,
                cond_img = pack["cond_img"],
                cond_img_ids = pack["cond_img_ids"],
                fg_mask   = pack["fg_mask"],
                fg_mask_ids = pack["fg_mask_ids"],
            )

            v_bg = tokens_to_latent(bg_pred_tok.float(), H_lat, W_lat)
            v_fg = tokens_to_latent(fg_pred_tok.float(), H_lat, W_lat)

            x1_bg_hat = z_t_bg - t_b4 * v_bg
            x1_fg_hat = z_t_fg - t_b4 * v_fg

        else: 
            full_sched = torch.as_tensor(
                get_schedule(num_steps, (H_lat * W_lat)//4, shift=True),
                device=device
            )
            if full_sched[0] < full_sched[-1]:
                full_sched = full_sched.flip(0)

            start_idx = int((full_sched - t_val).abs().argmin().item())
            t_sub = full_sched[start_idx : start_idx + max(1, recon_steps)]

            pack["bg"], pack["bg_ids"] = pack_tokens_from_latent(z_t_bg)
            pack["fg"], pack["fg_ids"] = pack_tokens_from_latent(z_t_fg)
            pack["bg"] = cast(pack["bg"])
            pack["fg"] = cast(pack["fg"])

            bg_tok_hat, fg_tok_hat = denoise_two_stream(
                model,
                pack["bg"], pack["bg_ids"],
                pack["fg"], pack["fg_ids"],
                pack["txt"], pack["txt_ids"], pack["vec"],
                pack["cond_img"], pack["cond_img_ids"],
                pack["fg_mask"], pack["fg_mask_ids"],
                timesteps=t_sub,
                guidance=1.0,
            )

            x1_bg_hat = tokens_to_latent(bg_tok_hat.float(), H_lat, W_lat)
            x1_fg_hat = tokens_to_latent(fg_tok_hat.float(), H_lat, W_lat)

    bg_rgb_hat   = base_ae.decode(x1_bg_hat.to(vae_dtype))
    hat_I_fg_hat = base_ae.decode(x1_fg_hat.to(vae_dtype))
    fg_rgba_hat  = rgba_ae.rgba_decoder(hat_I_fg_hat, x1_fg_hat.to(vae_dtype))


    alpha_hat = fg_rgba_hat[:, 3:4].clamp(0, 1)
    comp_hat  = alpha_hat * fg_rgba_hat[:, :3] + (1 - alpha_hat) * bg_rgb_hat

    return {
        "bg_rgb_hat": bg_rgb_hat,
        "fg_rgba_hat": fg_rgba_hat,
        "comp_hat": comp_hat,
        "bg_rgb_gt": bg,
        "fg_rgba_gt": fg_rgba_gt,
        "img_rgb_gt": img,
        "prompt": prompts,
    }




def main():
    model_name = "flux-dev"  
    device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
    mixed_precision = "bf16"

    compute_dtype = {
        "bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32
    }.get(mixed_precision, torch.float32)

    lora_checkpoint_path = "log/checkpoint-90000"  
    rgba_vae_ckpt_dir = "rgba_vae_logs_fixed_renorm/checkpoint-90000"  

    lora_rank = 512
    double_blocks_indices = None  
    single_blocks_indices = None 

    eval_data_json = "../datasets/eval.json"
    resolution = 512
    resolution_ref = None
    batch_size = 1

    num_steps = 100
    pe = "d"  
    guidance = 4.0
    start_mode = "recon"  
    t_ratio = 0.35
    recon_steps = 1
    noise_scale = 1.0
    seed = 0


    output_dir = "inference_results"
    os.makedirs(output_dir, exist_ok=True)

    print("Loading models...")
    model, vae, t5, clip = get_models(model_name, device=device)

    print("Loading RGBA VAE...")
    rgba_ae = load_rgba_vae_from_local(
        base_ae=vae,
        device=device,
        root_dir=rgba_vae_ckpt_dir,
    )

    print("Setting up LoRA...")
    model = set_lora(model, lora_rank, double_blocks_indices, single_blocks_indices, device)

    print(f"Converting model to {device} with dtype {compute_dtype}")
    model = model.to(device=device, dtype=compute_dtype)

    print("Loading LoRA weights...")
    model = load_lora_weights(model, lora_checkpoint_path, device)

    model.eval()
    vae.eval()
    t5.eval()
    clip.eval()
    rgba_ae.eval()

    model.requires_grad_(False)
    vae.requires_grad_(False)
    t5.requires_grad_(False)
    clip.requires_grad_(False)
    rgba_ae.requires_grad_(False)

    print("Loading dataset...")
    eval_dataset = FluxPairedDatasetV3(
        json_file=eval_data_json,
        resolution_img=resolution,
        resolution_ref=resolution_ref
    )
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=eval_dataset.collate_fn
    )

    print(f"Running inference on {len(eval_dataloader)} batches...")

    def tensor_to_pil(tensor):
        if tensor.dim() == 4:
            tensor = tensor[0]
        tensor = tensor.clamp(-1, 1)
        tensor = (tensor * 0.5 + 0.5) * 255
        tensor = tensor.cpu().byte().permute(1, 2, 0).numpy()
        return Image.fromarray(tensor)

    def alpha_to_pil(tensor):
        if tensor.dim() == 4:
            tensor = tensor[0]
        if tensor.shape[0] > 1:
            tensor = tensor[0:1]
        tensor = tensor.clamp(0, 1) * 255
        tensor = tensor.cpu().byte().squeeze().numpy()
        return Image.fromarray(tensor, mode='L')

    with torch.no_grad():
        for i, batch in enumerate(tqdm(eval_dataloader, desc="Inference")):
            result = inference_rgba_img2img(
                batch=batch,
                model=model,
                t5=t5,
                clip=clip,
                base_ae=vae,
                rgba_ae=rgba_ae,
                device=device,
                num_steps=num_steps,
                pe=pe,
                mixed_precision=mixed_precision,
            )

            batch_output_dir = os.path.join(output_dir, f"batch_{i:04d}")
            os.makedirs(batch_output_dir, exist_ok=True)

            bg_rgb_hat = tensor_to_pil(result["bg_rgb_hat"])
            fg_rgb_hat = tensor_to_pil(result["fg_rgba_hat"][:, :3])
            fg_alpha_hat = alpha_to_pil(result["fg_rgba_hat"][:, 3:4])
            comp_hat = tensor_to_pil(result["comp_hat"])

            bg_rgb_hat.save(os.path.join(batch_output_dir, "bg_hat.png"))
            fg_rgb_hat.save(os.path.join(batch_output_dir, "fg_rgb_hat.png"))
            fg_alpha_hat.save(os.path.join(batch_output_dir, "fg_alpha_hat.png"))
            comp_hat.save(os.path.join(batch_output_dir, "comp_hat.png"))

            if "bg_rgb_gt" in result:
                bg_rgb_gt = tensor_to_pil(result["bg_rgb_gt"])
                bg_rgb_gt.save(os.path.join(batch_output_dir, "bg_gt.png"))

            if "fg_rgba_gt" in result:
                fg_rgb_gt = tensor_to_pil(result["fg_rgba_gt"][:, :3])
                fg_alpha_gt = alpha_to_pil(result["fg_rgba_gt"][:, 3:4])
                fg_rgb_gt.save(os.path.join(batch_output_dir, "fg_rgb_gt.png"))
                fg_alpha_gt.save(os.path.join(batch_output_dir, "fg_alpha_gt.png"))

            if "img_rgb_gt" in result:
                img_rgb_gt = tensor_to_pil(result["img_rgb_gt"])
                img_rgb_gt.save(os.path.join(batch_output_dir, "img_gt.png"))


            if "prompt" in result:
                with open(os.path.join(batch_output_dir, "prompt.txt"), "w") as f:
                    f.write("\n".join(result["prompt"]))

            fg_rgba_combined = Image.new("RGBA", fg_rgb_hat.size)
            fg_rgba_combined.paste(fg_rgb_hat, (0, 0))
            fg_rgba_combined.putalpha(fg_alpha_hat)
            fg_rgba_combined.save(os.path.join(batch_output_dir, "fg_rgba_hat.png"))

            print(f"Saved batch {i} to {batch_output_dir}")

    print(f"Inference completed! Results saved to {output_dir}")


if __name__ == "__main__":
    main()
