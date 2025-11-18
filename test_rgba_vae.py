

import os
import json
from pathlib import Path
from typing import List

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import make_grid, save_image
from safetensors.torch import load_file


from uno.flux.util import load_ae
from uno.flux.modules.autoencoder import RGBATransparencyVAE, RGBATransparencyVAEConfig



CONFIG = {

    "CKPT_PATH": "rgba_vae_logs_fixed_use_gan1/checkpoint-40000/rgba_vae.safetensors",  
    "BASE_MODEL_NAME": "flux-dev",  
    "RESOLUTION": 512,
    "CENTER_CROP": False,


    "INPUTS": [
        "test/cat.png","test/dog.png","test/kid.png","test/man.png"
    ],

    "SAVE_GRID": "cmp_grid.png",     
    "SAVE_EACH_DIR": "cmp_each",      
    "SHOW_COMPOSITE": True,          
    "CHECKER_TILE": 16,               
    "DEVICE": "cuda:0",         
}





def _to01(x: torch.Tensor) -> torch.Tensor:
    """[-1,1] -> [0,1]"""
    return (x.clamp(-1, 1) * 0.5 + 0.5).float()

def _load_rgba(path: str, res: int, center_crop: bool):
    """读取 RGBA，resize/crop 到 res；返回 rgb[-1,1], a[0,1], 原始 rgba[0,1]"""
    im = Image.open(path).convert("RGBA")
    if center_crop:
        scale = res / min(im.size)
        im = im.resize((int(round(im.width * scale)), int(round(im.height * scale))), Image.BICUBIC)
        left = (im.width - res) // 2
        top  = (im.height - res) // 2
        im = im.crop((left, top, left + res, top + res))
    else:
        im = im.resize((res, res), Image.BICUBIC)
    t = transforms.ToTensor()(im)         
    rgb = t[:3] * 2.0 - 1.0           
    a   = t[3:4]                     
    return rgb, a, t

def _make_checker(h: int, w: int, tile: int = 16) -> torch.Tensor:
    import numpy as np
    yy, xx = np.mgrid[0:h, 0:w]
    m = ((yy // tile + xx // tile) % 2).astype("float32")
    img = (0.6 * m + 0.9 * (1 - m)) 
    return torch.from_numpy(img)[None, None] 

def _expand_inputs(items: List[str], valid_exts=(".png", ".webp")) -> List[str]:
    files = []
    for p in items:
        p = str(p)
        if not p:
            continue
        if os.path.isdir(p):
            for r, _, ns in os.walk(p):
                for n in ns:
                    if n.lower().endswith(valid_exts):
                        files.append(os.path.join(r, n))
        elif os.path.isfile(p):
            if p.lower().endswith(".json"):
                with open(p, "r", encoding="utf-8") as f:
                    arr = json.load(f)
                for e in arr:
                    path = e.get("path") if isinstance(e, dict) else e
                    if isinstance(path, str) and path.lower().endswith(valid_exts):
                        files.append(path)
            else:
                files.append(p)
        else:
            print(f"[WARN] Not found: {p}")
    files = sorted(list(dict.fromkeys(files)))
    if not files:
        raise RuntimeError("No RGBA inputs found.")
    return files


@torch.no_grad()
def main():
    cfg = CONFIG
    device = torch.device(cfg["DEVICE"] if (cfg["DEVICE"] == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"[INFO] device = {device}")

    # 1) 加载 base AE（冻结）
    base_ae = load_ae(cfg["BASE_MODEL_NAME"], device="cpu")
    for p in base_ae.parameters():
        p.requires_grad = False
    base_ae.eval().to(device)

    # 2) 构建 RGBA-VAE 并加载权重
    zc = base_ae.decoder.z_shape[1]
    vae_cfg = RGBATransparencyVAEConfig(z_channels=zc, lambda_offset=1e2, std_mode="channel")
    rgba_vae = RGBATransparencyVAE(base_ae=base_ae, cfg=vae_cfg).to(device).eval()

    state = load_file(cfg["CKPT_PATH"], device=str(device))
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = rgba_vae.load_state_dict(state, strict=False)
    print(f"[INFO] loaded {cfg['CKPT_PATH']}, missing={len(missing)}, unexpected={len(unexpected)}")

    # 3) 展开输入
    files = _expand_inputs(cfg["INPUTS"])
    print(f"[INFO] {len(files)} image(s) to test")

    rows = []
    if cfg["SAVE_EACH_DIR"]:
        os.makedirs(cfg["SAVE_EACH_DIR"], exist_ok=True)

    checker = _make_checker(cfg["RESOLUTION"], cfg["RESOLUTION"], cfg["CHECKER_TILE"]).to(device) \
              if cfg["SHOW_COMPOSITE"] else None

    for path in files:
        rgb_m11, a_01, _ = _load_rgba(path, cfg["RESOLUTION"], cfg["CENTER_CROP"])
        Ic = rgb_m11.unsqueeze(0).to(device)  
        Ia = a_01.unsqueeze(0).to(device)    

        # 模型前向
        rgba_hat, inter = rgba_vae(Ic, Ia, return_intermediates=True)
        hat_I = inter["hat_I_a"]
        x_a = inter["x_a"]
        x = inter["x"]
        print(f"x_a:{x_a.std()}")
        print(f"x:{x.std()}")
        gt_rgb01  = _to01(Ic)
        gt_a01    = Ia.clamp(0, 1)
        hat_rgb01 = _to01(rgba_hat[:, :3])
        hat_a01   = rgba_hat[:, 3:4].clamp(0, 1)
        id_rgb01  = _to01(hat_I)

        panels = [
            gt_rgb01,                 
            gt_a01.repeat(1,3,1,1),  
            hat_rgb01,                
            hat_a01.repeat(1,3,1,1),  
            id_rgb01,               
        ]
        if checker is not None:
            bg3 = checker.repeat(1, 3, 1, 1)
            comp = hat_a01 * hat_rgb01 + (1 - hat_a01) * bg3
            panels.append(comp)      

        row = torch.cat(panels, dim=0)    
        rows.append(row)

        if cfg["SAVE_EACH_DIR"]:
            grid = make_grid(row, nrow=row.shape[0], padding=2)
            out_path = os.path.join(cfg["SAVE_EACH_DIR"], f"{Path(path).stem}_cmp.png")
            save_image(grid, out_path)
            print(f"[SAVE] {out_path}")

    # 4) 汇总大图
    K = rows[0].shape[0]
    big = torch.cat(rows, dim=0)
    grid = make_grid(big, nrow=K, padding=4)
    save_image(grid, cfg["SAVE_GRID"])
    print(f"[DONE] saved grid: {cfg['SAVE_GRID']}")
    print("Columns:", " | ".join(
        ["GT RGB", "GT α", "Reco RGB", "Reco α", "Identity RGB"] + (["Composite"] if checker is not None else [])
    ))

if __name__ == "__main__":
    main()
