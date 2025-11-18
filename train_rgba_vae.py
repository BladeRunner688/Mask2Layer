# train_rgba_vae.py
import os, json, math, random, dataclasses, logging, gc
from dataclasses import dataclass
from typing import Optional, List
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from diffusers.optimization import get_scheduler
from safetensors.torch import save_file, load_file
from torchvision.utils import make_grid, save_image


from uno.flux.util import load_ae        
from uno.flux.modules.autoencoder import (
    RGBATransparencyVAE, RGBATransparencyVAEConfig
)


from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = '0, 4, 7'
class TransparentPNGRGBADataset(Dataset):
    def __init__(
        self,
        roots: List[str],
        resolution: int = 512,
        center_crop: bool = False,
        json_list: Optional[str] = None,
        valid_exts=(".png", ".webp"),
        list_base_dir: Optional[str] = None, 
        strict_exist: bool = False, 
    ):
        self.res = resolution
        self.center_crop = center_crop
        self.valid_exts = tuple(e.lower() for e in valid_exts)


        self._json_path = Path(json_list).resolve() if (json_list and os.path.isfile(json_list)) else None
        self._json_dir  = self._json_path.parent if self._json_path is not None else None
        self._list_base_dir = Path(list_base_dir).resolve() if list_base_dir else None
        self._roots = [Path(r).resolve() for r in (roots or [])]

        def _ext_ok(p: Path) -> bool:
            return p.suffix.lower() in self.valid_exts

        def _resolve_rel(p_str: str) -> Path:
            p = Path(p_str)
            if p.is_absolute():
                return p
            bases: List[Optional[Path]] = [self._list_base_dir, self._json_dir] + self._roots + [Path.cwd()]
            for base in bases:
                if base is None:
                    continue
                cand = (base / p).resolve()
                if cand.exists():
                    return cand
            return (self._list_base_dir or self._json_dir or Path.cwd()) / p

        paths: list[Path] = []

        if self._json_path is not None:
            import json as _json
            with open(self._json_path, "r", encoding="utf-8") as f:
                arr = _json.load(f)

            for entry in arr:
                p = entry.get("path") if isinstance(entry, dict) else entry
                if not isinstance(p, str):
                    continue
                if not any(p.lower().endswith(e) for e in self.valid_exts):
                    continue
                cand = _resolve_rel(p)
                if _ext_ok(cand):
                    paths.append(cand)
        else:
            for root in self._roots:
                if not root.exists(): continue
                for p in root.rglob("*"):
                    if p.is_file() and _ext_ok(p):
                        paths.append(p)

        exist_paths = [p for p in paths if p.exists()]
        missing = len(paths) - len(exist_paths)
        if missing > 0:
            print(f"[WARN] {missing} files listed but not found. "
                  f"Tip: set --list_base_dir /home/jiqihang/datasets")
            if strict_exist:
                raise FileNotFoundError("Some paths from JSON could not be resolved.")
        if len(exist_paths) == 0:
            raise RuntimeError("No transparent images found after resolving paths.")

        self.paths = [str(p) for p in sorted(set(exist_paths))]

        self.to_tensor = transforms.ToTensor()
        self.resize = transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BICUBIC)
        self.crop = transforms.CenterCrop(resolution) if center_crop else None

    def __len__(self): return len(self.paths)

    def _load_rgba(self, path: str):
        im = Image.open(path).convert("RGBA")
        if im.width != self.res or im.height != self.res:
            if self.center_crop:
                scale = self.res / min(im.size)
                im = im.resize((int(round(im.width*scale)), int(round(im.height*scale))), Image.BICUBIC)
                left = (im.width - self.res) // 2
                top  = (im.height - self.res) // 2
                im = im.crop((left, top, left + self.res, top + self.res))
            else:
                im = im.resize((self.res, self.res), Image.BICUBIC)
        rgba = self.to_tensor(im) 
        return rgba

    def __getitem__(self, idx):
        path = self.paths[idx]
        rgba = self._load_rgba(path) 
        rgb = rgba[:3] * 2.0 - 1.0 
        a   = rgba[3:4]             
        return {
            "Ic": rgb,
            "Ia": a,
            "rgba": torch.cat([rgb, a], dim=0)
        }


class NLayerDiscriminator(nn.Module):
    """70x70 PatchGAN"""
    def __init__(self, in_ch=4, ndf=64, n_layers=3):
        super().__init__()
        kw, padw = 4, 1
        seq = [nn.Conv2d(in_ch, ndf, kw, 2, padw), nn.LeakyReLU(0.2, True)]
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            seq += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kw, 2, padw, bias=False),
                nn.InstanceNorm2d(ndf * nf_mult),
                nn.LeakyReLU(0.2, True),
            ]
        seq += [
            nn.Conv2d(ndf * nf_mult, 1, kw, 1, padw) 
        ]
        self.model = nn.Sequential(*seq)
    def forward(self, x): return self.model(x)


@dataclass
class TrainArgs:
    # data
    data_roots: List[str] = dataclasses.field(default_factory=lambda: ["./data/transparent_pngs"])
    list_json: Optional[str] = None
    resolution: int = 512
    center_crop: bool = False
    batch_size: int = 4
    num_workers: int = 8
    # opt
    learning_rate: float = 1e-4
    betas: tuple = (0.9, 0.999)
    weight_decay: float = 0.0
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 500
    max_train_steps: int = 100_000
    gradient_accumulation_steps: int = 1
    seed: int = 42
    mixed_precision: str = "bf16"  # "no" | "fp16" | "bf16"
    # loss weights
    lambda_recon: float = 1.0
    lambda_identity: float = 0.4
    use_gan: bool = False
    lambda_gan: float = 0.1
    # model/base
    base_model_name: str = "flux-dev"  
    lambda_offset: float = 1e2
    std_mode: str = "channel"
    # ckpt/log
    project_dir: str = "./rgba_vae_logs_0.4"
    save_every: int = 2000
    log_every: int = 100
    wandb_project: Optional[str] = "rgba_vae_training"  
    wandb_run_name: Optional[str] = None  
    resume: Optional[str] = None  
    # ema
    use_ema: bool = True
    ema_decay: float = 0.999
    list_base_dir: Optional[str] = None   


def main(args: TrainArgs):
    os.makedirs(args.project_dir, exist_ok=True)
    accelerator = Accelerator(project_dir=args.project_dir, mixed_precision=args.mixed_precision,
                              gradient_accumulation_steps=args.gradient_accumulation_steps, log_with="wandb")
    logger = get_logger(__name__)
    logging.basicConfig(
        format=f"[RANK {accelerator.process_index}] " + "%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S", level=logging.INFO, force=True
    )
    set_seed(args.seed, device_specific=True)

    if accelerator.is_main_process and args.wandb_project:
        accelerator.init_trackers(
            project_name=args.wandb_project,
            config=dataclasses.asdict(args),
            init_kwargs={"wandb": {"name": args.wandb_run_name, "dir": args.project_dir}}
        )


    trainset = TransparentPNGRGBADataset(
        roots=args.data_roots,
        resolution=args.resolution,
        center_crop=args.center_crop,
        json_list=args.list_json,
        list_base_dir=args.list_base_dir,  
    )

    loader = DataLoader(
        trainset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )

    # --- 冻结 Base RGB VAE ---
    base_ae = load_ae(args.base_model_name, device="cpu")
    for p in base_ae.parameters(): p.requires_grad = False
    base_ae.eval()

    # --- 构建 RGBA VAE（只训练 E/D） ---
    rgba_cfg = RGBATransparencyVAEConfig(
        z_channels=base_ae.decoder.z_shape[1],
        lambda_offset=args.lambda_offset,
        std_mode=args.std_mode,
    )
    rgba_vae = RGBATransparencyVAE(base_ae=base_ae, cfg=rgba_cfg)

    # --- 判别器（可选） ---
    disc = NLayerDiscriminator(in_ch=4) if args.use_gan else None

    # --- 优化器 / 调度 ---
    params = list(p for p in rgba_vae.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(params, lr=args.learning_rate, betas=args.betas, weight_decay=args.weight_decay)
    if disc is not None:
        opt_d = torch.optim.AdamW(disc.parameters(), lr=args.learning_rate, betas=args.betas, weight_decay=0.0)

    # lr scheduler
    num_update_steps_per_epoch = math.ceil(len(loader) / args.gradient_accumulation_steps)
    lr_total = args.max_train_steps * accelerator.num_processes
    sch = get_scheduler(args.lr_scheduler, optimizer=opt, num_warmup_steps=args.lr_warmup_steps,
                        num_training_steps=lr_total)
    if disc is not None:
        sch_d = get_scheduler(args.lr_scheduler, optimizer=opt_d, num_warmup_steps=args.lr_warmup_steps,
                              num_training_steps=lr_total)

    # --- EMA（可选） ---
    ema_shadow = None

    # --- Resume（仅 RGBA VAE；base_ae 为冻结外部依赖） ---
    start_step = 0
    if args.resume:
        state = load_file(args.resume, device="cpu")
        missing, unexpected = rgba_vae.load_state_dict(state, strict=False)
        logger.info(f"Resume RGBA-VAE: missing={len(missing)} unexpected={len(unexpected)}")

 
    # --- 准备加速 ---
    loader, rgba_vae, opt, sch = accelerator.prepare(loader, rgba_vae, opt, sch)
    if disc is not None:
        disc, opt_d, sch_d = accelerator.prepare(disc, opt_d, sch_d)
    base_ae = base_ae.to(accelerator.device)  # 冻结但放到设备

    # --- EMA 初始化与断点恢复（放在 prepare 之后；使用 unwrap_model 确保无 "module." 前缀） ---
    if args.use_ema:
        base_state = accelerator.unwrap_model(rgba_vae).state_dict()
        ema_shadow = {k: v.detach().clone().float() for k, v in base_state.items()}
        if args.resume:
            ema_path = args.resume.replace(".safetensors", "_ema.safetensors")
            if os.path.isfile(ema_path):
                ema_state = load_file(ema_path, device="cpu")
                ema_state = {k.replace("module.", ""): v for k, v in ema_state.items()}
                for k, v in ema_state.items():
                    if k in ema_shadow:
                        ema_shadow[k].copy_(v.to(dtype=ema_shadow[k].dtype))
        for p in ema_shadow.values():
            p.requires_grad = False

    # --- 训练 ---
    global_step = start_step
    rgba_vae.train()
    if disc is not None: disc.train()

    progress = range(args.max_train_steps)
    from tqdm import tqdm
    if accelerator.is_main_process:
        progress = tqdm(progress, total=args.max_train_steps, desc="steps")

    while global_step < args.max_train_steps:
        for batch in loader:
            with accelerator.accumulate(rgba_vae):
                Ic = batch["Ic"].to(accelerator.device)            
                Ia = batch["Ia"].to(accelerator.device)           

                rgba_hat, inter = rgba_vae(Ic, Ia, return_intermediates=True)
                hat_I_a = inter["hat_I_a"]
                I_pm    = Ic * Ia  

                loss_id = F.l1_loss(hat_I_a, I_pm)

                alpha_hat = rgba_hat[:, 3:4].clamp(0,1)
                loss_recon_rgb   = F.l1_loss(rgba_hat[:, :3], Ic)
                loss_recon_alpha = F.l1_loss(alpha_hat, Ia)
                loss_recon = loss_recon_rgb + loss_recon_alpha

                loss_g = 0.0
                if disc is not None:
                    def to01(x): return (x.clamp(-1,1) * 0.5 + 0.5)
                    real_rgba = torch.cat([to01(Ic), Ia], dim=1)
                    fake_rgba = torch.cat([to01(rgba_hat[:, :3]), rgba_hat[:, 3:4].clamp(0,1)], dim=1).detach()

                    pred_real = disc(real_rgba)
                    pred_fake = disc(fake_rgba)
                    loss_d = 0.5 * (F.mse_loss(pred_real, torch.ones_like(pred_real)) +
                                    F.mse_loss(pred_fake, torch.zeros_like(pred_fake)))
                    accelerator.backward(loss_d)
                    opt_d.step(); sch_d.step(); opt_d.zero_grad()

                    pred_g = disc(torch.cat([to01(rgba_hat[:, :3]), rgba_hat[:, 3:4].clamp(0,1)], dim=1))
                    loss_g = F.mse_loss(pred_g, torch.ones_like(pred_g))

                loss = args.lambda_recon * loss_recon + args.lambda_identity * loss_id
                if disc is not None:
                    loss = loss + args.lambda_gan * loss_g

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    torch.nn.utils.clip_grad_norm_(rgba_vae.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad()

                if args.use_ema and accelerator.sync_gradients:
                    with torch.no_grad():
                        m = args.ema_decay
                        base_state = accelerator.unwrap_model(rgba_vae).state_dict()
                        for k, v in base_state.items():
                            ema_shadow[k].mul_(m).add_(
                                v.detach().to(dtype=ema_shadow[k].dtype),
                                alpha=1.0 - m
                            )

            if accelerator.is_main_process and global_step % args.log_every == 0:
                logs = {
                    "loss/total": loss.detach().item(),
                    "loss/recon": loss_recon.detach().item(),
                    "loss/identity": loss_id.detach().item(),
                    "lr": sch.get_last_lr()[0],
                }
                if disc is not None:
                    logs["loss/gan_g"] = float(loss_g)
                    logs["loss/gan_d"] = loss_d.detach().item() if disc is not None else 0.0

                if "std_est" in inter:
                    x_std_val = inter["std_est"]
                    logs["debug/x_std_mean"] = x_std_val.mean().item()
                    logs["debug/x_std_max"] = x_std_val.max().item()
                    logs["debug/x_std_min"] = x_std_val.min().item()
                    x_eps_val = inter.get("x_eps", None)
                    if x_eps_val is not None:
                        logs["debug/x_eps_mean_abs"] = x_eps_val.abs().mean().item()
                        offset_mag = args.lambda_offset * x_std_val.mean().item() * x_eps_val.abs().mean().item()
                        logs["debug/offset_magnitude"] = offset_mag

                if "x" in inter and "x_a" in inter:
                    x_val = inter["x"]
                    x_a_val = inter["x_a"]
                    logs["debug/x_mean"] = x_val.mean().item()
                    logs["debug/x_std"] = x_val.std().item()
                    logs["debug/x_a_mean"] = x_a_val.mean().item()
                    logs["debug/x_a_std"] = x_a_val.std().item()

                accelerator.log(logs, step=global_step)

                with torch.no_grad():
                    def to01(x):
                        return (x.clamp(-1,1)*0.5+0.5).float()

                    B = min(4, Ic.shape[0])
                    panels = []
                    wandb_images = {
                        "viz/gt_rgb": [],
                        "viz/gt_alpha": [],
                        "viz/hat_rgb": [],
                        "viz/hat_alpha": [],
                        "viz/identity_rgb": [],
                    }

                    for i in range(B):
                        gt_rgb  = to01(Ic[i:i+1])            
                        gt_a    = Ia[i:i+1].clamp(0,1)         
                        hat_rgb = to01(rgba_hat[i:i+1,:3])     
                        hat_a   = rgba_hat[i:i+1,3:4].clamp(0,1)
                        id_rgb  = to01(inter["hat_I_a"][i:i+1]) 

                        def to3(x):
                            return x if x.shape[1] == 3 else x.repeat(1,3,1,1)

                        row = torch.cat([to3(gt_rgb), to3(gt_a), to3(hat_rgb), to3(hat_a), to3(id_rgb)], dim=0)
                        panels.append(row)

    
                        if i == 0 and accelerator.log_with is not None and "wandb" in accelerator.log_with:
                            import wandb
                            wandb_images["viz/gt_rgb"].append(wandb.Image(gt_rgb[0].detach().cpu(), caption="GT RGB"))
                            wandb_images["viz/gt_alpha"].append(wandb.Image(to3(gt_a)[0].detach().cpu(), caption="GT Alpha"))
                            wandb_images["viz/hat_rgb"].append(wandb.Image(hat_rgb[0].detach().cpu(), caption="Pred RGB"))
                            wandb_images["viz/hat_alpha"].append(wandb.Image(to3(hat_a)[0].detach().cpu(), caption="Pred Alpha"))
                            wandb_images["viz/identity_rgb"].append(wandb.Image(id_rgb[0].detach().cpu(), caption="Identity RGB"))

                    grid = make_grid(torch.cat(panels, dim=0), nrow=5, padding=2)
                    samples_dir = os.path.join(args.project_dir, "samples")
                    os.makedirs(samples_dir, exist_ok=True)
                    save_path = os.path.join(samples_dir, f"step-{global_step:06d}.png")
                    save_image(grid, save_path)

                    if accelerator.is_main_process and args.wandb_project:
                        import wandb

                        wandb.log(
                            {"viz/grid": wandb.Image(grid.detach().cpu())},
                            step=global_step, commit=False
                        )
                        for k, im_list in wandb_images.items():
                            if len(im_list) > 0:
                                wandb.log({k: im_list[0]}, step=global_step, commit=False)

                        wandb.log({}, step=global_step, commit=True)


            if accelerator.is_main_process and global_step > 0 and global_step % args.save_every == 0:
                save_dir = os.path.join(args.project_dir, f"checkpoint-{global_step}")
                os.makedirs(save_dir, exist_ok=True)
                to_save = ema_shadow if (args.use_ema and ema_shadow is not None) else \
                          accelerator.unwrap_model(rgba_vae).state_dict()

                save_file({k: v.cpu() for k, v in to_save.items()},
                          os.path.join(save_dir, "rgba_vae.safetensors"))

                raw_state = accelerator.unwrap_model(rgba_vae).state_dict()
                save_file({k: v.cpu() for k, v in raw_state.items()},
                          os.path.join(save_dir, "rgba_vae_raw.safetensors"))

                meta = {
                    "base_model_name": args.base_model_name,
                    "lambda_offset": args.lambda_offset,
                    "std_mode": args.std_mode,
                    "resolution": args.resolution,

                    "offset_base_ch": rgba_cfg.offset_base_ch,
                    "offset_num_down": rgba_cfg.offset_num_down,
                    "recon_feat_ch": rgba_cfg.recon_feat_ch,
                    "z_channels": rgba_cfg.z_channels,
                }
                with open(os.path.join(save_dir, "meta.json"), "w") as f:
                    json.dump(meta, f, indent=2)
                accelerator.print(f"[saved] {save_dir}")

                torch.cuda.empty_cache(); gc.collect()

            global_step += 1
            if accelerator.is_main_process:
                if isinstance(progress, list): pass
                else: progress.update(1)
            if global_step >= args.max_train_steps:
                break

    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    import transformers
    parser = transformers.HfArgumentParser([TrainArgs])
    (args,) = parser.parse_args_into_dataclasses(args_file_flag="--config")
    main(args)
