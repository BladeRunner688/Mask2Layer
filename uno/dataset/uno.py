import json
import os

import numpy as np
import torch
import torchvision.transforms.functional as TVF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Normalize, ToTensor


# def bucket_images(images: list[torch.Tensor], resolution: int = 512):
#     bucket_override=[
#         # h    w
#         (256, 768),
#         (320, 768),
#         (320, 704),
#         (384, 640),
#         (448, 576),
#         (512, 512),
#         (576, 448),
#         (640, 384),
#         (704, 320),
#         (768, 320),
#         (768, 256)
#     ]
#     bucket_override = [(int(h / 512 * resolution), int(w / 512 * resolution)) for h, w in bucket_override]
#     bucket_override = [(h // 16 * 16, w // 16 * 16) for h, w in bucket_override]

#     aspect_ratios = [image.shape[-2] / image.shape[-1] for image in images]
#     mean_aspect_ratio = np.mean(aspect_ratios)
    
#     new_h, new_w = bucket_override[0]
#     min_aspect_diff = np.abs(new_h / new_w - mean_aspect_ratio)
#     for h, w in bucket_override:
#         aspect_diff = np.abs(h / w - mean_aspect_ratio)
#         if aspect_diff < min_aspect_diff:
#             min_aspect_diff = aspect_diff
#             new_h, new_w = h, w
    
#     images = [TVF.resize(image, (new_h, new_w)) for image in images]
#     images = torch.stack(images, dim=0)
#     return images

# class FluxPairedDatasetV2(Dataset):
#     def __init__(self, json_file: str, resolution: int, resolution_ref: int | None = None):
#         super().__init__()
#         self.json_file = json_file
#         self.resolution = resolution
#         self.resolution_ref = resolution_ref if resolution_ref is not None else resolution
#         self.image_root = os.path.dirname(json_file)

#         with open(self.json_file, "rt") as f:
#             self.data_dicts = json.load(f)
        
#         self.transform = Compose([
#             ToTensor(),
#             Normalize([0.5], [0.5]),
#         ])
    
#     def __getitem__(self, idx):
#         data_dict = self.data_dicts[idx]
#         image_paths = [data_dict["image_path"]] if "image_path" in data_dict else data_dict["image_paths"]
#         txt = data_dict["prompt"]
#         image_tgt_path = data_dict.get("image_tgt_path", None)
#         # image_tgt_path = data_dict.get("image_paths", None)[0]  # TODO: for debugging delete it when release paired data pipeline
#         ref_imgs = [
#             Image.open(os.path.join(self.image_root, path)).convert("RGB")
#             for path in image_paths
#         ]
#         ref_imgs = [self.transform(img) for img in ref_imgs]
#         img = None
#         if image_tgt_path is not None:
#             img = Image.open(os.path.join(self.image_root, image_tgt_path)).convert("RGB")
#             img = self.transform(img)

#         return {
#             "img": img,
#             "txt": txt,
#             "ref_imgs": ref_imgs,
#         }

#     def __len__(self):
#         return len(self.data_dicts)
    
#     def collate_fn(self, batch):
#         img = [data["img"] for data in batch]
#         txt = [data["txt"] for data in batch]
#         ref_imgs = [data["ref_imgs"] for data in batch]
#         assert all([len(ref_imgs[0]) == len(ref_imgs[i]) for i in range(len(ref_imgs))])

#         n_ref = len(ref_imgs[0])

#         img = bucket_images(img, self.resolution)
#         ref_imgs_new = []
#         for i in range(n_ref):
#             ref_imgs_i = [refs[i] for refs in ref_imgs]
#             ref_imgs_i = bucket_images(ref_imgs_i, self.resolution_ref)
#             ref_imgs_new.append(ref_imgs_i)

#         return {
#             "txt": txt,
#             "img": img,
#             "ref_imgs": ref_imgs_new,
#         }

# if __name__ == '__main__':
#     import argparse
#     from pprint import pprint
#     parser = argparse.ArgumentParser()
#     # parser.add_argument("--json_file", type=str, required=True)
#     parser.add_argument("--json_file", type=str, default="datasets/fake_train_data.json")
#     args = parser.parse_args()
#     dataset = FluxPairedDatasetV2(args.json_file, 512)
#     dataloder = DataLoader(dataset, batch_size=4, collate_fn=dataset.collate_fn)

#     for i, data_dict in enumerate(dataloder):
#         pprint(i)
#         pprint(data_dict)
#         breakpoint()

import json, os
import numpy as np
import torch
import torchvision.transforms.functional as TVF
from PIL import Image
from torch.utils.data import Dataset
from typing import Optional, List, Dict, Any

from torchvision.transforms import Compose, Normalize, ToTensor

def bucket_images(images: list[torch.Tensor], resolution: int = 512):
    # 预设桶（可调），会根据 resolution 等比放缩，且落到16的倍数
    bucket_override = [
        (256, 768),(320, 768),(320, 704),(384, 640),
        (448, 576),(512, 512),(576, 448),(640, 384),
        (704, 320),(768, 320),(768, 256)
    ]
    bucket_override = [(int(h / 512 * resolution), int(w / 512 * resolution)) for h, w in bucket_override]
    bucket_override = [(h // 16 * 16, w // 16 * 16) for h, w in bucket_override]

    aspect_ratios = [img.shape[-2] / img.shape[-1] for img in images]  # C,H,W
    mean_ar = float(np.mean(aspect_ratios))

    # 选最接近平均纵横比的桶
    new_h, new_w = bucket_override[0]
    min_diff = abs(new_h / new_w - mean_ar)
    for h, w in bucket_override:
        diff = abs(h / w - mean_ar)
        if diff < min_diff:
            min_diff, new_h, new_w = diff, h, w

    images = [TVF.resize(x, (new_h, new_w)) for x in images]   # 张量 resize
    return torch.stack(images, 0)  # (B,C,H,W)


class FluxPairedDatasetV2(Dataset):
    def __init__(self, json_file: str, resolution: int, resolution_ref: int | None = None):
        super().__init__()
        self.json_file = json_file
        self.resolution = resolution
        self.resolution_ref = resolution_ref if resolution_ref is not None else resolution
        self.image_root = os.path.dirname(json_file)

        with open(self.json_file, "rt") as f:
            self.data_dicts = json.load(f)
        
        self.transform = Compose([
            ToTensor(),
            Normalize([0.5], [0.5]),
        ])
    
    def __getitem__(self, idx):
        data_dict = self.data_dicts[idx]
        image_paths = [data_dict["image_path"]] if "image_path" in data_dict else data_dict["image_paths"]
        txt = data_dict["prompt"]
        image_tgt_path = data_dict.get("image_tgt_path", None)
        # image_tgt_path = data_dict.get("image_paths", None)[0]  # TODO: for debugging delete it when release paired data pipeline
        ref_imgs = [
            Image.open(os.path.join(self.image_root, path)).convert("RGB")
            for path in image_paths
        ]
        ref_imgs = [self.transform(img) for img in ref_imgs]
        img = None
        if image_tgt_path is not None:
            img = Image.open(os.path.join(self.image_root, image_tgt_path)).convert("RGB")
            img = self.transform(img)

        return {
            "img": img,
            "txt": txt,
            "ref_imgs": ref_imgs,
        }

    def __len__(self):
        return len(self.data_dicts)
    
    def collate_fn(self, batch):
        img = [data["img"] for data in batch]
        txt = [data["txt"] for data in batch]
        ref_imgs = [data["ref_imgs"] for data in batch]
        assert all([len(ref_imgs[0]) == len(ref_imgs[i]) for i in range(len(ref_imgs))])

        n_ref = len(ref_imgs[0])
        if None not in img:
            img = bucket_images(img, self.resolution)
        ref_imgs_new = []
        for i in range(n_ref):
            ref_imgs_i = [refs[i] for refs in ref_imgs]
            ref_imgs_i = bucket_images(ref_imgs_i, self.resolution_ref)
            ref_imgs_new.append(ref_imgs_i)

        return {
            "txt": txt,
            "img": img,
            "ref_imgs": ref_imgs_new,
        }


class FluxPairedDatasetV3(Dataset):
    """
    JSON 示例:
    {
      "prompt": "...",
      "image_tgt_path": "...",            # 合成后目标RGB
      "image_tgt_path_bg": "...",         # 背景RGB
      "image_tgt_paths_fg": ["..."],      # 前景图(期望 RGBA；若为 RGB 会自动补 Alpha)
      "image_paths": ["..."]              # 前景mask列表（单通道，作为 Alpha 的优先来源）
    }

    返回:
        txt: str
        img: Tensor[3,H,W] or None        # RGB, 归一化到 [-1,1]
        bg : Tensor[3,H,W] or None        # RGB, 归一化到 [-1,1]
        fg_imgs: List[Tensor[4,H,W]]      # RGBA: RGB∈[-1,1], A∈[0,1]
        fg_masks: List[Tensor[1,H,W]]     # 原始mask（可选），值域[0,1]
    """
    def __init__(
        self,
        json_file: str,
        resolution_img: int,
        resolution_ref: Optional[int] = None,
        binarize_mask: bool = False,
        mask_threshold: float = 0.5,
    ):
        super().__init__()
        self.json_file = json_file
        self.root = os.path.dirname(json_file)
        self.resolution_img = resolution_img
        self.resolution_ref = resolution_ref if resolution_ref is not None else resolution_img
        self.binarize_mask = binarize_mask
        self.mask_threshold = mask_threshold

        with open(self.json_file, "rt", encoding="utf-8") as f:
            self.items: List[Dict[str, Any]] = json.load(f)

        # RGB：ToTensor->[0,1]，再线性映射到[-1,1]
        self.tf_rgb = Compose([
            ToTensor(),
            Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        # RGBA：先 ToTensor 得到 [0,1]，再只对 RGB 做 [-1,1]，Alpha 保持 [0,1]
        self.tf_rgba_to_tensor = ToTensor()
        # mask：ToTensor，保持[0,1]
        self.tf_mask = Compose([ToTensor()])

    def _load_rgb(self, rel_path: str) -> torch.Tensor:
        img = Image.open(os.path.join(self.root, rel_path)).convert("RGB")
        return self.tf_rgb(img)  # (3,H,W) in [-1,1]

    def _load_mask(self, rel_path: str) -> torch.Tensor:
        m = Image.open(os.path.join(self.root, rel_path)).convert("L")
        t = self.tf_mask(m)  # (1,H,W) in [0,1]
        if self.binarize_mask:
            t = (t > self.mask_threshold).float()
        return t

    def _load_rgba_with_fallback(
        self,
        rel_path: str,
        mask_tensor: Optional[torch.Tensor] = None,   # (1,H,W) in [0,1]
    ) -> torch.Tensor:
        """
        返回 (4,H,W)：
          - RGB: 归一化到 [-1,1]
          - A  : 保持 [0,1]
        若文件非 RGBA，则优先用 mask_tensor 作为 Alpha；否则用全 1。
        """
        pil = Image.open(os.path.join(self.root, rel_path))
        # 拿到 ToTensor 之后的 [0,1]
        if pil.mode == "RGBA":
            t = self.tf_rgba_to_tensor(pil)  # (4,H,W) in [0,1]
            rgb, a = t[:3], t[3:4]
        else:
            # RGB 路径
            rgb = self.tf_rgba_to_tensor(pil.convert("RGB"))  # (3,H,W) in [0,1]
            if mask_tensor is not None:
                # 对齐到图像分辨率
                if mask_tensor.shape[-2:] != rgb.shape[-2:]:
                    mask_tensor = torch.nn.functional.interpolate(
                        mask_tensor.unsqueeze(0), size=rgb.shape[-2:], mode="nearest"
                    ).squeeze(0)
                a = mask_tensor.clamp(0, 1).to(dtype=rgb.dtype)
            else:
                a = torch.ones((1, *rgb.shape[-2:]), dtype=rgb.dtype)

        # RGB -> [-1,1]；Alpha 不变
        rgb = rgb * 2.0 - 1.0
        return torch.cat([rgb, a], dim=0)  # (4,H,W)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        d = self.items[idx]
        txt = d.get("prompt", "")
        if not isinstance(txt, str):
            txt = "" if txt is None else str(txt)


        img = self._load_rgb(d["image_tgt_path"]) if d.get("image_tgt_path") else None
        bg  = self._load_rgb(d["image_tgt_path_bg"]) if d.get("image_tgt_path_bg") else None

        # 先读取所有 mask，后面作为 RGBA 的 Alpha 备选
        masks: List[torch.Tensor] = []
        mask_paths = d.get("image_paths", []) or []
        for p in mask_paths:
            masks.append(self._load_mask(p))

        # 读取前景为 RGBA（若无 A，用同 index 的 mask 或全 1）
        fg_imgs: List[torch.Tensor] = []
        fg_paths = d.get("image_tgt_paths_fg", []) or []
        for i, p in enumerate(fg_paths):
            mask_i = masks[i] if i < len(masks) else None
            fg_imgs.append(self._load_rgba_with_fallback(p, mask_i))

        return {
            "txt": txt,
            "img": img,           # (3,H,W) or None, [-1,1]
            "bg":  bg,            # (3,H,W) or None, [-1,1]
            "fg_imgs": fg_imgs,   # list of (4,H,W): RGB∈[-1,1], A∈[0,1]
            "fg_masks": masks,    # list of (1,H,W) in [0,1]
        }

    def __len__(self) -> int:
        return len(self.items)

    def collate_fn(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        txt = [b["txt"] for b in batch]

        imgs = [b["img"] for b in batch]
        imgs = bucket_images(imgs, self.resolution_img) if all(v is not None for v in imgs) else None

        bgs = [b["bg"] for b in batch]
        bgs = bucket_images(bgs, self.resolution_img) if all(v is not None for v in bgs) else None

        # 前景 RGBA：对齐每个参考位
        fg_imgs_list = [b["fg_imgs"] for b in batch]
        n_ref_img = 0 if len(fg_imgs_list) == 0 else len(fg_imgs_list[0])
        assert all(len(lst) == n_ref_img for lst in fg_imgs_list), \
            "所有样本的 image_tgt_paths_fg 数量必须一致"

        fg_imgs_bucketed: List[torch.Tensor] = []
        for i in range(n_ref_img):
            ith = [lst[i] for lst in fg_imgs_list]                 # list of (4,H,W)
            fg_imgs_bucketed.append(bucket_images(ith, self.resolution_ref))  # -> (B,4,H,W)

        # 原始 mask（可选，用于可视化或其它损失）
        fg_masks_list = [b["fg_masks"] for b in batch]
        n_ref_mask = 0 if len(fg_masks_list) == 0 else len(fg_masks_list[0])
        assert all(len(lst) == n_ref_mask for lst in fg_masks_list), \
            "所有样本的 image_paths（mask）数量必须一致"

        fg_masks_bucketed: List[torch.Tensor] = []
        for i in range(n_ref_mask):
            ith = [lst[i] for lst in fg_masks_list]                 # list of (1,H,W)
            fg_masks_bucketed.append(bucket_images(ith, self.resolution_ref))  # -> (B,1,H,W)

        return {
            "txt": txt,
            "img": imgs,                  # (B,3,H,W) or None
            "bg": bgs,                    # (B,3,H,W) or None
            "fg_imgs": fg_imgs_bucketed,  # len = n_ref_img, each (B,4,H,W)
            "fg_masks": fg_masks_bucketed # len = n_ref_mask, each (B,1,H,W)
        }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_file", type=str, required=True)
    parser.add_argument("--res", type=int, default=512)
    parser.add_argument("--res_ref", type=int, default=None)
    parser.add_argument("--binarize_mask", action="store_true")
    parser.add_argument("--mask_thresh", type=float, default=0.5)
    args = parser.parse_args()

    dataset = FluxPairedDatasetV3(
        json_file=args.json_file,
        resolution_img=args.res,
        resolution_ref=args.res_ref,
        binarize_mask=args.binarize_mask,
        mask_threshold=args.mask_thresh,
    )
    dl = DataLoader(dataset, batch_size=4, collate_fn=dataset.collate_fn)
    for i, batch in enumerate(dl):
        print("step:", i)
        for k, v in batch.items():
            if isinstance(v, list):
                print(k, [tuple(x.shape) for x in v])
            elif torch.is_tensor(v) or v is None:
                print(k, None if v is None else tuple(v.shape))
            else:
                print(k, type(v))
        break