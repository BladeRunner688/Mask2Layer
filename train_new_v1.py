import dataclasses
import gc
import itertools
import logging
import os
import random
import wandb
from copy import deepcopy
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F
import transformers
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from diffusers.optimization import get_scheduler
from einops import rearrange
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from tqdm import tqdm

from uno.dataset.uno import FluxPairedDatasetV3
from uno.flux.sampling import (
    denoise, get_noise, get_schedule, prepare_multi_ip, unpack,
    prepare_fg_bg_multi_cond, denoise_two_stream, tokens_to_latent, pack_tokens_from_latent
)
from uno.flux.util import load_ae, load_clip, load_flow_model, load_t5, set_lora

if TYPE_CHECKING:
    from uno.flux.model_v2 import Flux
    from uno.flux.modules.autoencoder import AutoEncoder
    from uno.flux.modules.conditioner import HFEmbedder

from uno.flux.modules.autoencoder import AutoEncoder as BaseAE
from uno.flux.modules.autoencoder import RGBATransparencyVAE, RGBATransparencyVAEConfig
import uno.flux.modules.layers as L

os.environ['CUDA_VISIBLE_DEVICES'] = '0,4,7'

logger = get_logger(__name__)

def get_models(name: str, device, offload: bool=False):
    t5 = load_t5(device, max_length=512)
    clip = load_clip(device)
    model = load_flow_model(name, device="cpu")
    vae = load_ae(name, device="cpu" if offload else device)
    return model, vae, t5, clip

def inference(
    batch: dict,
    model: "Flux", t5: "HFEmbedder", clip: "HFEmbedder", ae: "AutoEncoder",
    accelerator: Accelerator,
    seed: int = 0,
    pe: Literal["d", "h", "w", "o"] = "d"
) -> Image.Image:
    ref_imgs = batch["ref_imgs"]
    prompt = batch["txt"]
    neg_prompt = ''
    width, height = 512, 512
    num_steps = 25
    x = get_noise(
        1, height, width,
        device=accelerator.device,
        dtype=torch.bfloat16,
        seed=seed + accelerator.process_index
    )
    timesteps = get_schedule(
        num_steps,
        (width // 8) * (height // 8) // (16 * 16),
        shift=True,
    )
    with torch.no_grad():
        ref_imgs = [
            ae.encode(ref_img_.to(accelerator.device, torch.float32)).to(torch.bfloat16)
            for ref_img_ in ref_imgs
        ]
        inp_cond = prepare_multi_ip(
            t5=t5, clip=clip, img=x, prompt=prompt,
            ref_imgs=ref_imgs,
            pe=pe
        )

        x = denoise(
            model,
            **inp_cond,
            timesteps=timesteps,
            guidance=4,
        )

        x = unpack(x.float(), height, width)
        x = ae.decode(x)

    x1 = x.clamp(-1, 1)
    x1 = rearrange(x1[-1], "c h w -> h w c")
    output_img = Image.fromarray((127.5 * (x1 + 1.0)).cpu().byte().numpy())

    return output_img



@torch.no_grad()
def inference_rgba(
    batch: dict,
    model: "Flux",
    t5: "HFEmbedder", clip: "HFEmbedder",
    base_ae: BaseAE, rgba_ae: RGBATransparencyVAE,
    accelerator: Accelerator,
    num_steps: int = 25,
    pe: Literal["d","h","w","o"] = "d",
    guidance: float = 4.0,
    start_mode: Literal["noise","recon","recon_fewsteps"] = "recon",
    t_ratio: float = 0.35,      
    recon_steps: int = 1,          
    noise_scale: float = 1.0,       
    seed: int | None = 0,
):
    model.eval(); t5.eval(); clip.eval()
    device = accelerator.device
    compute_dtype = {
        "bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32
    }.get(accelerator.mixed_precision, torch.float32)

    def cast(x):
        if x is None: return None
        if isinstance(x, torch.Tensor): return x.to(device=device, dtype=compute_dtype)
        if isinstance(x, (tuple,list)): return type(x)(t.to(device=device, dtype=compute_dtype) for t in x)
        return x
    def cast_ids(x):
        if x is None: return None
        if isinstance(x, torch.Tensor): return x.to(device=device, dtype=torch.long)
        if isinstance(x, (tuple,list)): return type(x)(t.to(device=device, dtype=torch.long) for t in x)
        return x

    g = torch.Generator(device=device) if seed is not None else None
    if g is not None: g.manual_seed(seed + accelerator.process_index)

    img = batch["img"].to(device, torch.float32)          
    fg_mask_list = [m.to(device, torch.float32) for m in batch["fg_masks"]]
    prompts = batch["txt"]
    fg_rgba = batch["fg_imgs"][0].to(device, torch.float32)
    z_obs = base_ae.encode(img)       
    vae_dtype = next(base_ae.parameters()).dtype
    B, C_lat, H_lat, W_lat = z_obs.shape


    if len(fg_mask_list) == 0:
        m_lat = torch.zeros((B,1,H_lat,W_lat), device=device, dtype=z_obs.dtype)
    else:
        ms = [torch.nn.functional.interpolate(m, size=(H_lat,W_lat), mode="bilinear", align_corners=False) for m in fg_mask_list]
        m_lat = torch.clamp(torch.max(torch.stack(ms,0),0).values, 0, 1).to(z_obs.dtype)


    if start_mode == "noise":
        z_bg0 = torch.randn_like(z_obs, generator=g)
        z_fg0 = torch.randn_like(z_obs, generator=g)
        image_tokens = (H_lat * W_lat) // 4
        timesteps = torch.as_tensor(get_schedule(num_steps, image_tokens, shift=True), device=device)
        if timesteps[0] < timesteps[-1]: timesteps = timesteps.flip(0)

        fg_mask_z_list = [base_ae.encode(m.repeat(1,3,1,1)) for m in fg_mask_list]
        pack = prepare_fg_bg_multi_cond(
            t5=t5, clip=clip,
            z_bg=torch.zeros_like(z_bg0), z_fg=torch.zeros_like(z_fg0),
            prompt=prompts, cond_img_z=z_obs, fg_mask_z_list=fg_mask_z_list, pe=pe
        )
        bg_tok, bg_ids = pack_tokens_from_latent(z_bg0)
        fg_tok, fg_ids = pack_tokens_from_latent(z_fg0)
        pack["bg"], pack["bg_ids"] = bg_tok, bg_ids
        pack["fg"], pack["fg_ids"] = fg_tok, fg_ids

        for k in ("bg","fg","txt","vec","cond_img","fg_mask"): pack[k] = cast(pack[k])
        for k in ("bg_ids","fg_ids","txt_ids","cond_img_ids","fg_mask_ids"): pack[k] = cast_ids(pack[k])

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

        sched = torch.as_tensor(get_schedule(999, (H_lat*W_lat)//4, shift=True), device=device)
        idx = int(round((len(sched)-1) * float(t_ratio)))
        t_val = sched[idx]
        t_b  = t_val.view(1).repeat(B).to(device=device, dtype=compute_dtype)   # [B]
        t_b4 = t_b[:,None,None,None].to(z_obs.dtype)

        eps_fg = torch.randn_like(z_fg_prior) * noise_scale
        eps_bg = torch.randn_like(z_bg_prior) * noise_scale
        zt_fg = (1 - t_b4) * z_fg_prior + t_b4 * eps_fg
        zt_bg = (1 - t_b4) * z_bg_prior + t_b4 * eps_bg


        fg_mask_z_list = [base_ae.encode(m.repeat(1,3,1,1)) for m in fg_mask_list]
        pack = prepare_fg_bg_multi_cond(
            t5=t5, clip=clip,
            z_bg=torch.zeros_like(zt_bg), z_fg=torch.zeros_like(zt_fg),
            prompt=prompts, cond_img_z=z_obs, fg_mask_z_list=fg_mask_z_list, pe=pe
        )
        bg_tok, bg_ids = pack_tokens_from_latent(zt_bg)
        fg_tok, fg_ids = pack_tokens_from_latent(zt_fg)
        pack["bg"], pack["bg_ids"] = bg_tok, bg_ids
        pack["fg"], pack["fg_ids"] = fg_tok, fg_ids
        for k in ("bg","fg","txt","vec","cond_img","fg_mask"): pack[k] = cast(pack[k])
        for k in ("bg_ids","fg_ids","txt_ids","cond_img_ids","fg_mask_ids"): pack[k] = cast_ids(pack[k])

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
            timesteps_full = torch.as_tensor(get_schedule(num_steps, (H_lat*W_lat)//4, shift=True), device=device)
            if timesteps_full[0] < timesteps_full[-1]: timesteps_full = timesteps_full.flip(0)
            start_idx = int((timesteps_full - t_val).abs().argmin().item())
            t_trunc = timesteps_full[start_idx : start_idx + max(1,recon_steps)]
            pack["bg"], pack["bg_ids"] = pack_tokens_from_latent(zt_bg)
            pack["fg"], pack["fg_ids"] = pack_tokens_from_latent(zt_fg)
            for k in ("bg","fg"): pack[k] = cast(pack[k])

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

    bg_rgb_hat   = base_ae.decode(z_bg_hat.to(vae_dtype))
    hat_I_fg_hat = base_ae.decode(z_fg_hat.to(vae_dtype))
    fg_rgba_hat  = rgba_ae.rgba_decoder(hat_I_fg_hat, z_fg_hat.to(vae_dtype))

    alpha_hat = fg_rgba_hat[:, 3:4].clamp(0, 1)
    comp_hat  = alpha_hat * fg_rgba_hat[:, :3] + (1 - alpha_hat) * bg_rgb_hat

    return {
        "bg_rgb_hat": bg_rgb_hat, "fg_rgba_hat": fg_rgba_hat, "comp_hat": comp_hat,
        "bg_rgb_gt": batch.get("bg", img).to(vae_dtype),                  
        "fg_rgba_gt": fg_rgba.to(vae_dtype),                               
        "img_rgb_gt": img.to(vae_dtype),
        "prompt": prompts,
    }



def to_device_dtype(x, device, dtype):
    return x.to(device=device, dtype=dtype)

def _latest_ckpt_dir(root: str) -> str | None:
    if not os.path.isdir(root):
        return None
    dirs = [d for d in os.listdir(root) if d.startswith("checkpoint-")]
    if not dirs:
        return root
    dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
    return os.path.join(root, dirs[-1])

def _pick_safetensors(path: str) -> str | None:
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


def resume_from_checkpoint(
    resume_from_checkpoint: str | None | Literal["latest"],
    project_dir: str,
    accelerator: Accelerator,
    dit: "Flux",
    dit_ema_dict: dict | None = None,
) -> tuple["Flux", torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler, dict | None, int]:
    # Potentially load in the weights and states from a previous save
    if resume_from_checkpoint is None:
        return dit, dit_ema_dict, 0

    if resume_from_checkpoint == "latest":
        # Get the most recent checkpoint
        dirs = os.listdir(project_dir)
        dirs = [d for d in dirs if d.startswith("checkpoint")]
        dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
        if len(dirs) == 0:
            accelerator.print(
                f"Checkpoint '{resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            return dit, dit_ema_dict, 0
        path = dirs[-1]

        global_step = int(path.split("-")[1])
        resume_path = os.path.join(project_dir, path, 'dit_lora.safetensors')
        resume_ema_path = os.path.join(project_dir, path, 'dit_lora_ema.safetensors')
    else:
        global_step = 0
        resume_path = resume_from_checkpoint
        resume_ema_path = resume_from_checkpoint


    accelerator.print(f"Resuming from checkpoint {resume_path}")
    lora_state = load_file(
        resume_path,
        device=accelerator.device.__str__()
    )
    unwarp_dit = accelerator.unwrap_model(dit)
    unwarp_dit.load_state_dict(lora_state, strict=False)

    if dit_ema_dict is not None:
        dit_ema_dict = load_file(
            resume_ema_path,
            device=accelerator.device.__str__()
        )
        dit_ema_dict = {f"module.{k}": v for k, v in dit_ema_dict.items() if k in unwarp_dit.state_dict()}
    
    return dit, dit_ema_dict, global_step

@dataclasses.dataclass
class TrainArgs:
    ## accelerator
    project_dir: str | None = "log"
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16"
    gradient_accumulation_steps: int = 1
    seed: int = 42
    wandb_project_name: str | None = None
    wandb_run_name: str | None = None

    ## model
    model_name: Literal["flux-dev", "flux-schnell"] = "flux-dev"
    lora_rank: int = 512
    double_blocks_indices: list[int] | None = dataclasses.field(
        default=None,
        metadata={"help": "Indices of double blocks to apply LoRA. None means all double blocks."}
    )
    single_blocks_indices: list[int] | None = dataclasses.field(
        default=None,
        metadata={"help": "Indices of double blocks to apply LoRA. None means all single blocks."}
    )
    pe: Literal["d", "h", "w", "o"] = "d"
    gradient_checkpoint: bool = True
    ema: bool = False
    ema_interval: int = 1
    ema_decay: float = 0.99


    ## optimizer
    learning_rate: float = 1e-5
    adam_betas: list[float] = dataclasses.field(default_factory=lambda: [0.9, 0.999])
    adam_eps: float = 1e-8
    adam_weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    ## lr_scheduler
    lr_scheduler: str = "constant"
    lr_warmup_steps: int = 100
    max_train_steps: int = 100000

    ## dataloader
    # TODO: change to your own dataset, or use one data syenthsize pipeline comming in the future. stay tuned
    train_data_json: str = "../datasets/output_data.json"
    batch_size: int = 1
    text_dropout: float = 0.1                                
    resolution: int = 512
    resolution_ref: int | None = None  

    eval_data_json: str = "../datasets/eval.json"
    eval_batch_size: int = 1
    
    eval_dataset_root: str = "/home/jiqihang/datasets"
    lambda_consist: float = 1.0                              
    lambda_dm: float = 1.0
    rgba_vae_ckpt_dir: str = "rgba_vae_logs_fixed_new/checkpoint-90000"
    ## misc
    resume_from_checkpoint: str | None | Literal["latest"] = None
    checkpointing_steps: int = 1000

def main(
    args: TrainArgs,
):
    ## accelerator
    deepspeed_plugins = {
        "dit": DeepSpeedPlugin(hf_ds_config='config/deepspeed/zero2_config.json'),
        "t5": DeepSpeedPlugin(hf_ds_config='config/deepspeed/zero3_config.json'),
        "clip": DeepSpeedPlugin(hf_ds_config='config/deepspeed/zero3_config.json')
    }
    accelerator = Accelerator(
        project_dir=args.project_dir,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        deepspeed_plugins=deepspeed_plugins,
        log_with="wandb",
    )
    set_seed(args.seed, device_specific=True)
    accelerator.init_trackers(
        project_name=args.wandb_project_name,
        config=args.__dict__,
        init_kwargs={
            "wandb": {
                "name": args.wandb_run_name,
                "dir": accelerator.project_dir,
            },
        },
    )
    weight_dtype = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "no": torch.float32,
    }.get(accelerator.mixed_precision, torch.float32)

    ## logger
    logging.basicConfig(
        format=f"[RANK {accelerator.process_index}] " + "%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
        force=True
    )
    logger.info(accelerator.state)
    logger.info("Training script launched", main_process_only=False)

    ## model
    dit, vae, t5, clip = get_models(
        name=args.model_name,
        device=accelerator.device,
    )
    rgba_ae = load_rgba_vae_from_local(
        base_ae=vae,
        device=accelerator.device,
        root_dir=args.rgba_vae_ckpt_dir,
        lambda_offset=1e2,
        std_mode="channel",
    )
    vae.requires_grad_(False)
    t5.requires_grad_(False)
    clip.requires_grad_(False)
    rgba_ae.requires_grad_(False)
    dit.requires_grad_(False)
    
    dit = set_lora(dit, args.lora_rank, args.double_blocks_indices, args.single_blocks_indices, accelerator.device)
    dit.train()
    dit.gradient_checkpointing = args.gradient_checkpoint

    ## ema
    dit_ema_dict = {
        f"module.{k}": deepcopy(v).requires_grad_(False) for k, v in dit.named_parameters() if v.requires_grad
    } if args.ema else None

    ## optimizer and lr scheduler
    optimizer = torch.optim.AdamW(
        [p for p in dit.parameters() if p.requires_grad],
        lr=args.learning_rate,
        betas=args.adam_betas,
        weight_decay=args.adam_weight_decay,
        eps=args.adam_eps,
    )
    
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    ## resume
    (
        dit,
        dit_ema_dict,
        global_step
    ) = resume_from_checkpoint(
        args.resume_from_checkpoint,
        project_dir=args.project_dir,
        accelerator=accelerator,
        dit=dit,
        dit_ema_dict=dit_ema_dict
    )

    # dataloader
    dataset = FluxPairedDatasetV3(
        json_file=args.train_data_json,
        resolution_img=args.resolution, resolution_ref=args.resolution_ref
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=dataset.collate_fn
    )
    eval_dataset = FluxPairedDatasetV3(
        json_file=args.eval_data_json,
        resolution_img=args.resolution, resolution_ref=args.resolution_ref
    )
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=eval_dataset.collate_fn
    )

    dataloader = accelerator.prepare_data_loader(dataloader)
    eval_dataloader = accelerator.prepare_data_loader(eval_dataloader)

    def infinite_dataloader(dataloader):
        while True:
            for batch in dataloader:
                yield batch
            gc.collect()

    dataloader = infinite_dataloader(dataloader)  # as infinite fetch data loader
    ## parallel
    accelerator.state.select_deepspeed_plugin("dit")
    dit, optimizer, lr_scheduler = accelerator.prepare(dit, optimizer, lr_scheduler) 
    accelerator.state.select_deepspeed_plugin("t5")
    t5 = accelerator.prepare(t5)  # type: torch.nn.Module
    accelerator.state.select_deepspeed_plugin("clip")
    clip = accelerator.prepare(clip)  # type: torch.nn.Module

    ## noise scheduler
    timesteps = get_schedule(
        999,
        (args.resolution // 8) * (args.resolution // 8) // 4,
        shift=True,
    )
    timesteps = torch.tensor(timesteps, device=accelerator.device)
    total_batch_size = args.batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Instantaneous batch size per device = {args.batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    logger.info(f"  Total validation prompts = {len(eval_dataloader)}")

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=global_step,
        desc="Steps",
        total=args.max_train_steps,
        disable=not accelerator.is_local_main_process,
    )

    train_loss = 0.0
    while global_step < (args.max_train_steps):
        batch = next(dataloader)
        prompts = [txt_ if random.random() > args.text_dropout else "" for txt_ in batch["txt"]]
        img = batch["img"]
        bg  = batch["bg"]
        fg_rgba_list = [x for x in batch["fg_imgs"]]
        fg_mask_list = [m for m in batch["fg_masks"]]
        
        with torch.no_grad():
            fg_rgba = batch["fg_imgs"][0]
            fg_rgb, fg_alpha = fg_rgba[:, :3], fg_rgba[:, 3:4]
            #noisy latent
            z_bg        = vae.encode(bg.to(accelerator.device).to(torch.float32))

            _, fg_inter = rgba_ae(fg_rgb, fg_alpha, return_intermediates=True)
            z_fg = fg_inter["x_a"].to(accelerator.device)

            #条件输入
            cond_img_z  = vae.encode(img.to(accelerator.device).to(torch.float32))
            fg_mask_z_list = []
            for m in fg_mask_list:
                m3 = m.repeat(1, 3, 1, 1).to(accelerator.device).to(torch.float32)
                fg_mask_z_list.append(vae.encode(m3))
            
            inp = prepare_fg_bg_multi_cond(
                t5=t5, clip=clip,
                z_bg=z_bg, z_fg=z_fg,
                prompt=prompts,
                cond_img_z=cond_img_z,
                fg_mask_z_list=fg_mask_z_list,
                pe=args.pe,
            )

            
            bs = img.shape[0]
            t = torch.randint(0, 1000, (bs,), device=accelerator.device)
            t = timesteps[t]

            t_b = t[:, None, None, None]
            eps_bg = torch.randn_like(z_bg, device=accelerator.device)
            eps_fg = torch.randn_like(z_fg, device=accelerator.device)
            z_t_bg = (1 - t_b) * z_bg + t_b * eps_bg
            z_t_fg = (1 - t_b) * z_fg + t_b * eps_fg

            bg_tok, bg_ids = pack_tokens_from_latent(z_t_bg)        # NEW
            fg_tok, fg_ids = pack_tokens_from_latent(z_t_fg)        # NEW
            inp["bg"], inp["bg_ids"] = bg_tok, bg_ids
            inp["fg"], inp["fg_ids"] = fg_tok, fg_ids
            guidance_vec = torch.full((z_t_bg.shape[0],), 1, device=z_t_bg.device, dtype=z_t_bg.dtype)


        with accelerator.accumulate(dit):
            # Predict the noise residual and compute loss
            dev = next(dit.parameters()).device
            wdtype = weight_dtype
            bg_pred_tok, fg_pred_tok = dit(
                bg=to_device_dtype(inp["bg"], dev, wdtype),
                bg_ids=inp["bg_ids"].to(device=dev),
                fg=to_device_dtype(inp["fg"], dev, wdtype),
                fg_ids=inp["fg_ids"].to(device=dev),
                txt=to_device_dtype(inp["txt"], dev, wdtype),
                txt_ids=inp["txt_ids"].to(device=dev),
                y=to_device_dtype(inp["vec"], dev, wdtype),
                timesteps=to_device_dtype(t, dev, wdtype),
                guidance=to_device_dtype(guidance_vec, dev, wdtype),
                cond_img=None if inp["cond_img"] is None else to_device_dtype(inp["cond_img"], dev, wdtype),
                cond_img_ids=None if inp["cond_img_ids"] is None else inp["cond_img_ids"].to(device=dev),
                fg_mask=None if inp["fg_mask"] is None else [to_device_dtype(x, dev, wdtype) for x in inp["fg_mask"]],
                fg_mask_ids=None if inp["fg_mask_ids"] is None else [x.to(device=dev) for x in inp["fg_mask_ids"]],
            )


            H_lat, W_lat = z_bg.shape[-2], z_bg.shape[-1]
            v_bg = tokens_to_latent(bg_pred_tok.float(), H_lat, W_lat)
            v_fg = tokens_to_latent(fg_pred_tok.float(), H_lat, W_lat)

            loss_dm_bg = F.mse_loss(v_bg.float(), (eps_bg - z_bg).float(), reduction="mean")
            loss_dm_fg = F.mse_loss(v_fg.float(), (eps_fg - z_fg).float(), reduction="mean")

            x1_bg_hat = z_t_bg - t_b * v_bg
            x1_fg_hat = z_t_fg - t_b * v_fg

            vae_dtype = next(vae.parameters()).dtype
            with torch.no_grad():
                bg_rgb_hat   = vae.decode(x1_bg_hat.to(vae_dtype)).float()
                hat_I_fg_hat = vae.decode(x1_fg_hat.to(vae_dtype)).float()
            fg_rgba_hat = rgba_ae.rgba_decoder(hat_I_fg_hat, x1_fg_hat.to(vae_dtype)).float()

            fg_rgba_gt = fg_rgba.float()
            bg_rgb_gt  = bg.float()
            img_rgb_gt = img.float()

            loss_img_bg = F.l1_loss(bg_rgb_hat,  bg_rgb_gt)
            loss_img_fg = F.l1_loss(fg_rgba_hat, fg_rgba_gt)

            alpha_hat = fg_rgba_hat[:, 3:4].clamp(0, 1)
            comp_hat  = alpha_hat * fg_rgba_hat[:, :3] + (1 - alpha_hat) * bg_rgb_hat
            loss_comp = F.l1_loss(comp_hat, img_rgb_gt)

            loss = loss_dm_bg + loss_dm_fg + 0.5 * (loss_img_bg + loss_img_fg) + 0.5 * loss_comp


            # Gather the losses across all processes for logging (if we use distributed training).
            avg_loss = accelerator.gather(loss.repeat(args.batch_size)).mean()
            train_loss += avg_loss.item() / args.gradient_accumulation_steps

            # Backpropagate
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(dit.parameters(), args.max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

        # Checks if the accelerator has performed an optimization step behind the scenes
        if accelerator.sync_gradients:
            progress_bar.update(1)
            global_step += 1
            def _mean_scalar(x: torch.Tensor) -> float:
                gathered = accelerator.gather_for_metrics(x.detach().view(1))
                return gathered.mean().item()

            metrics = {
                "loss/total": train_loss,
                "loss/dm_bg": _mean_scalar(loss_dm_bg),
                "loss/dm_fg": _mean_scalar(loss_dm_fg),
                "loss/img_bg":         _mean_scalar(loss_img_bg),
                "loss/img_fg":         _mean_scalar(loss_img_fg),
                "loss/comp":           _mean_scalar(loss_comp),
                "sched/lr": lr_scheduler.get_last_lr()[0],
                "noise/t_mean": _mean_scalar(t.mean()),
                "noise/t_std": _mean_scalar(t.std()),
            }

            accelerator.log(metrics, step=global_step)
            train_loss = 0.0

        if accelerator.sync_gradients and dit_ema_dict is not None and global_step % args.ema_interval == 0:
            src_dict = dit.state_dict()
            for tgt_name in dit_ema_dict:
                dit_ema_dict[tgt_name].data.lerp_(src_dict[tgt_name].to(dit_ema_dict[tgt_name]), 1 - args.ema_decay)

        if accelerator.sync_gradients and global_step % args.checkpointing_steps == 0:
            logger.info(f"saving checkpoint in {global_step=}")
            save_path = os.path.join(args.project_dir, f"checkpoint-{global_step}")
            if accelerator.is_main_process:
                os.makedirs(save_path, exist_ok=True)

            # save
            accelerator.wait_for_everyone()
            unwrapped_model = accelerator.unwrap_model(dit)
            unwrapped_model_state = unwrapped_model.state_dict()
            requires_grad_key = [k for k, v in unwrapped_model.named_parameters() if v.requires_grad]
            unwrapped_model_state = {k: unwrapped_model_state[k] for k in requires_grad_key}

            if accelerator.is_main_process:
                accelerator.save(
                    unwrapped_model_state,
                    os.path.join(save_path, 'dit_lora.safetensors'),
                    safe_serialization=True
                )
            
            unwrapped_opt = accelerator.unwrap_model(optimizer)
            if accelerator.is_main_process:
                accelerator.save(unwrapped_opt.state_dict(), os.path.join(save_path, 'optimizer.bin'))
            logger.info(f"Saved state to {save_path}")

            if args.ema and accelerator.is_main_process:
                accelerator.save(
                    {k.split("module.")[-1]: v for k, v in dit_ema_dict.items()},
                    os.path.join(save_path, 'dit_lora_ema.safetensors'),
                    safe_serialization=True
                )
            
            # log
            images_tgt, images_bg_gt, images_fg_rgb_gt, images_fg_alpha_gt = [], [], [], []
            images_bg_hat, images_fg_rgb_hat, images_fg_alpha_hat, images_comp_hat = [], [], [], []
            images_masks = []

            bs = img.shape[0]

            def to_rgb_wandb(t):
                return (t.clamp(-1, 1)[batch_idx] * 0.5 + 0.5).float() # 移除批次维度

            def to_alpha_wandb(t1):
                return t1[batch_idx].clamp(0, 1).float() # 移除批次维度

            for batch_idx in range(min(bs, 8)):
                images_tgt.append(wandb.Image(to_rgb_wandb(img), caption=f"gt_img | {prompts[batch_idx]}"))
                images_bg_gt.append(wandb.Image(to_rgb_wandb(bg), caption="gt_bg"))
                fg_rgb_gt = fg_rgba[:, :3]
                fg_alpha_gt = fg_rgba[:, 3:4]
                images_fg_rgb_gt.append(wandb.Image(to_rgb_wandb(fg_rgb_gt), caption="gt_fg_rgb"))
                images_fg_alpha_gt.append(wandb.Image(to_alpha_wandb(fg_alpha_gt), caption="gt_fg_alpha"))


                images_bg_hat.append(wandb.Image(to_rgb_wandb(bg_rgb_hat), caption="hat_bg"))
                images_fg_rgb_hat.append(wandb.Image(to_rgb_wandb(fg_rgba_hat[:, :3]), caption="hat_fg_rgb"))
                images_fg_alpha_hat.append(wandb.Image(to_alpha_wandb(fg_rgba_hat[:, 3:4]), caption="hat_fg_alpha"))
                images_comp_hat.append(wandb.Image(to_rgb_wandb(comp_hat), caption="hat_comp"))

                if len(fg_mask_list) > 0:
                    for mi, m in enumerate(fg_mask_list[:4]):
                        images_masks.append(
                            wandb.Image(to_alpha_wandb(m), caption=f"cond_mask_{mi}")
                        )

            log_payload = {
                "train/gt_img": images_tgt,
                "train/gt_bg": images_bg_gt,
                "train/gt_fg_rgb": images_fg_rgb_gt,
                "train/gt_fg_alpha": images_fg_alpha_gt,

                "train/hat_bg": images_bg_hat,
                "train/hat_fg_rgb": images_fg_rgb_hat,
                "train/hat_fg_alpha": images_fg_alpha_hat,
                "train/hat_comp": images_comp_hat,
            }

            if len(images_masks) > 0:
                log_payload["train/cond_masks"] = images_masks

            accelerator.log(log_payload, step=global_step)

            # validate
            dit.eval()
            torch.set_grad_enabled(False)

            K = 4
            for i, batch_eval in enumerate(eval_dataloader):
                if i >= K: break
                vis = inference_rgba(
                    batch_eval, dit, t5, clip, base_ae=vae, rgba_ae=rgba_ae,
                    accelerator=accelerator, num_steps=25, pe=args.pe, guidance=4.0
                )

                def to_wandb(x):
                    x = x.clamp(-1, 1)
                    if x.ndim == 4:
                        x = x[0]
                        x = (x * 0.5 + 0.5).float()
                    return wandb.Image(x)
                accelerator.log({
                    f"eval/bg_hat_{i}": to_wandb(vis["bg_rgb_hat"]),
                    f"eval/fg_hat_{i}": to_wandb(vis["fg_rgba_hat"][:,:3]),  
                    f"eval/fg_alpha_{i}": wandb.Image((vis["fg_rgba_hat"][0,3:4].clamp(0,1)).float()),
                    f"eval/comp_hat_{i}": to_wandb(vis["comp_hat"]),
                    f"eval/gt_bg_{i}": to_wandb(vis["bg_rgb_gt"]),
                    f"eval/gt_fg_{i}": to_wandb(vis["fg_rgba_gt"][:,:3]),
                    f"eval/gt_alpha_{i}": wandb.Image((vis["fg_rgba_gt"][0,3:4].clamp(0,1)).float()),
                    f"eval/gt_img_{i}": to_wandb(vis["img_rgb_gt"]),
                }, step=global_step)


            if args.ema:
                original_state_dict = dit.state_dict()
                dit.load_state_dict(dit_ema_dict, strict=False)
                for batch in eval_dataloader:
                    result = inference(batch, dit, t5, clip, vae, accelerator, seed=0)
                    accelerator.log({f"eval_ema_gen_{i}": wandb.Image(result, caption=batch["txt"][-1])}, step=global_step)
                dit.load_state_dict(original_state_dict, strict=False)
            
            torch.cuda.empty_cache()
            gc.collect()
            torch.set_grad_enabled(True)
            dit.train()
            accelerator.wait_for_everyone()

        logs = {"step_loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
        progress_bar.set_postfix(**logs)
    
    accelerator.wait_for_everyone()
    accelerator.end_training()

if __name__ == "__main__":
    parser = transformers.HfArgumentParser([TrainArgs])
    args_tuple = parser.parse_args_into_dataclasses(args_file_flag="--config")
    main(*args_tuple)
