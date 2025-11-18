# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates. All rights reserved.
# Copyright (c) 2024 Black Forest Labs and The XLabs-AI Team. All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass
from typing import Tuple

import torch
from einops import rearrange
from torch import Tensor, nn


@dataclass
class AutoEncoderParams:
    resolution: int
    in_channels: int
    ch: int
    out_ch: int
    ch_mult: list[int]
    num_res_blocks: int
    z_channels: int
    scale_factor: float
    shift_factor: float


def swish(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)


class AttnBlock(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

        self.norm = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)

        self.q = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.k = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def attention(self, h_: Tensor) -> Tensor:
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        b, c, h, w = q.shape
        q = rearrange(q, "b c h w -> b 1 (h w) c").contiguous()
        k = rearrange(k, "b c h w -> b 1 (h w) c").contiguous()
        v = rearrange(v, "b c h w -> b 1 (h w) c").contiguous()
        h_ = nn.functional.scaled_dot_product_attention(q, k, v)

        return rearrange(h_, "b 1 (h w) c -> b c h w", h=h, w=w, c=c, b=b)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.proj_out(self.attention(x))


class ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels

        self.norm1 = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=1e-6, affine=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        if self.in_channels != self.out_channels:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        h = x
        h = self.norm1(h)
        h = swish(h)
        h = self.conv1(h)

        h = self.norm2(h)
        h = swish(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)

        return x + h


class Downsample(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        # no asymmetric padding in torch conv, must do it ourselves
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x: Tensor):
        pad = (0, 1, 0, 1)
        x = nn.functional.pad(x, pad, mode="constant", value=0)
        x = self.conv(x)
        return x


class Upsample(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: Tensor):
        x = nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
        x = self.conv(x)
        return x


class Encoder(nn.Module):
    def __init__(
        self,
        resolution: int,
        in_channels: int,
        ch: int,
        ch_mult: list[int],
        num_res_blocks: int,
        z_channels: int,
    ):
        super().__init__()
        self.ch = ch
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels
        # downsampling
        self.conv_in = nn.Conv2d(in_channels, self.ch, kernel_size=3, stride=1, padding=1)

        curr_res = resolution
        in_ch_mult = (1,) + tuple(ch_mult)
        self.in_ch_mult = in_ch_mult
        self.down = nn.ModuleList()
        block_in = self.ch
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks):
                block.append(ResnetBlock(in_channels=block_in, out_channels=block_out))
                block_in = block_out
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in)
                curr_res = curr_res // 2
            self.down.append(down)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in, out_channels=block_in)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in, out_channels=block_in)

        # end
        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=block_in, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(block_in, 2 * z_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        # downsampling
        hs = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1])
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # middle
        h = hs[-1]
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)
        # end
        h = self.norm_out(h)
        h = swish(h)
        h = self.conv_out(h)
        return h


class Decoder(nn.Module):
    def __init__(
        self,
        ch: int,
        out_ch: int,
        ch_mult: list[int],
        num_res_blocks: int,
        in_channels: int,
        resolution: int,
        z_channels: int,
    ):
        super().__init__()
        self.ch = ch
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels
        self.ffactor = 2 ** (self.num_resolutions - 1)

        # compute in_ch_mult, block_in and curr_res at lowest res
        block_in = ch * ch_mult[self.num_resolutions - 1]
        curr_res = resolution // 2 ** (self.num_resolutions - 1)
        self.z_shape = (1, z_channels, curr_res, curr_res)

        # z to block_in
        self.conv_in = nn.Conv2d(z_channels, block_in, kernel_size=3, stride=1, padding=1)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in, out_channels=block_in)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in, out_channels=block_in)

        # upsampling
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks + 1):
                block.append(ResnetBlock(in_channels=block_in, out_channels=block_out))
                block_in = block_out
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in)
                curr_res = curr_res * 2
            self.up.insert(0, up)  # prepend to get consistent order

        # end
        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=block_in, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(block_in, out_ch, kernel_size=3, stride=1, padding=1)

    def forward(self, z: Tensor) -> Tensor:
        # z to block_in
        h = self.conv_in(z)

        # middle
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)

        # upsampling
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](h)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        # end
        h = self.norm_out(h)
        h = swish(h)
        h = self.conv_out(h)
        return h


class DiagonalGaussian(nn.Module):
    def __init__(self, sample: bool = True, chunk_dim: int = 1):
        super().__init__()
        self.sample = sample
        self.chunk_dim = chunk_dim

    def forward(self, z: Tensor) -> Tensor:
        mean, logvar = torch.chunk(z, 2, dim=self.chunk_dim)
        if self.sample:
            std = torch.exp(0.5 * logvar)
            return mean + std * torch.randn_like(mean)
        else:
            return mean


class AutoEncoder(nn.Module):
    def __init__(self, params: AutoEncoderParams):
        super().__init__()
        self.encoder = Encoder(
            resolution=params.resolution,
            in_channels=params.in_channels,
            ch=params.ch,
            ch_mult=params.ch_mult,
            num_res_blocks=params.num_res_blocks,
            z_channels=params.z_channels,
        )
        self.decoder = Decoder(
            resolution=params.resolution,
            in_channels=params.in_channels,
            ch=params.ch,
            out_ch=params.out_ch,
            ch_mult=params.ch_mult,
            num_res_blocks=params.num_res_blocks,
            z_channels=params.z_channels,
        )
        self.reg = DiagonalGaussian()

        self.scale_factor = params.scale_factor
        self.shift_factor = params.shift_factor

    def encode(self, x: Tensor) -> Tensor:
        z = self.reg(self.encoder(x))
        z = self.scale_factor * (z - self.shift_factor)
        return z

    def decode(self, z: Tensor) -> Tensor:
        z = z / self.scale_factor + self.shift_factor
        return self.decoder(z)

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))



def swish(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1, gn: int = 32):
        super().__init__()
        def pick_groups(in_channels: int, prefer: int = 32) -> int:
            if in_channels % prefer == 0:
                return prefer
            for g in [16, 8, 4, 2, 1]:
                if in_channels % g == 0:
                    return g
            return 1 
        groups = pick_groups(in_ch, gn)
        self.norm = nn.GroupNorm(groups, in_ch, eps=1e-6, affine=True)
        self.act = nn.SiLU()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(self.act(self.norm(x)))


class ResBlock(nn.Module):
    def __init__(self, ch: int, hid: int | None = None, gn: int = 32):
        super().__init__()
        hid = hid or ch
        self.block1 = ConvBlock(ch, hid, gn=gn)
        self.block2 = ConvBlock(hid, ch, gn=gn)
    def forward(self, x):
        return x + self.block2(self.block1(x))



class LatentOffsetEncoder(nn.Module):
    def __init__(self, in_ch: int = 4, base_ch: int = 64, num_down: int = 4, z_channels: int = 4):
        super().__init__()
        ch = base_ch
        layers = [ConvBlock(in_ch, ch)]
        for _ in range(num_down):
            layers += [
                ResBlock(ch),
                nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1),  # 下采样 /2
            ]
        layers += [
            ResBlock(ch),
            nn.Conv2d(ch, z_channels, kernel_size=3, stride=1, padding=1),
        ]
        self.net = nn.Sequential(*layers)
        self.net[-1].weight.data.zero_()
        self.net[-1].bias.data.zero_()

    def forward(self, Ic: Tensor, Ia: Tensor, target_hw: Tuple[int, int]) -> Tensor:
        x = torch.cat([Ic, Ia], dim=1)
        x = self.net(x)                  
        H_lat, W_lat = target_hw
        if x.shape[-2:] != (H_lat, W_lat):
            x = torch.nn.functional.interpolate(x, size=(H_lat, W_lat), mode="bilinear", align_corners=False)
        return x



class LatentUpsampler(nn.Module):
    def __init__(self, z_channels: int, out_ch: int = 64, num_up: int = 4):
        super().__init__()
        ch = out_ch
        self.in_conv = ConvBlock(z_channels, ch)
        ups = []
        for _ in range(num_up):
            ups += [
                ResBlock(ch),
                nn.ConvTranspose2d(ch, ch, kernel_size=4, stride=2, padding=1),  # 上采样 x2
            ]
        ups += [ResBlock(ch)]
        self.ups = nn.Sequential(*ups)
    def forward(self, z: Tensor, target_hw: Tuple[int, int]) -> Tensor:
        h = self.in_conv(z)
        h = self.ups(h)
        H, W = target_hw
        if h.shape[-2:] != (H, W):
            h = torch.nn.functional.interpolate(h, size=(H, W), mode="bilinear", align_corners=False)
        return h


class RGBAReconDecoder(nn.Module):
    def __init__(self, z_channels: int, feat_ch: int = 64, out_ch: int = 4):
        super().__init__()
        self.up = LatentUpsampler(z_channels=z_channels, out_ch=feat_ch, num_up=4)
        self.fuse = nn.Sequential(
            ConvBlock(feat_ch + 3, feat_ch),
            ResBlock(feat_ch),
            ResBlock(feat_ch),
            ConvBlock(feat_ch, feat_ch),
            nn.Conv2d(feat_ch, out_ch, kernel_size=3, stride=1, padding=1),
        )
    def forward(self, hat_I: Tensor, z_a: Tensor) -> Tensor:
        if hat_I.device != z_a.device:
            z_a = z_a.to(device=hat_I.device)

        B, _, H, W = hat_I.shape
        f = self.up(z_a, (H, W))               
        x = torch.cat([hat_I, f], dim=1)       
        rgba = self.fuse(x)                   
        return rgba



@dataclass
class RGBATransparencyVAEConfig:
    z_channels: int              
    offset_base_ch: int = 64
    offset_num_down: int = 4
    recon_feat_ch: int = 64
    lambda_offset: float = 1e2   
    std_mode: str = "channel"   


class RGBATransparencyVAE(nn.Module):
    def __init__(self, base_ae: nn.Module, cfg: RGBATransparencyVAEConfig):
        super().__init__()
        self.base_ae = base_ae
        for p in self.base_ae.parameters():
            p.requires_grad = False
        self.base_ae.eval()

        z_shape = self.base_ae.decoder.z_shape
        assert z_shape[1] == cfg.z_channels, f"z_channels mismatch: base {z_shape[1]} vs cfg {cfg.z_channels}"
        self.z_channels = cfg.z_channels
        self.H_lat, self.W_lat = z_shape[2], z_shape[3]

        self.offset_encoder = LatentOffsetEncoder(
            in_ch=4, base_ch=cfg.offset_base_ch, num_down=cfg.offset_num_down, z_channels=self.z_channels
        )

        self.rgba_decoder = RGBAReconDecoder(z_channels=self.z_channels, feat_ch=cfg.recon_feat_ch, out_ch=4)

        self.lambda_offset = cfg.lambda_offset

        if cfg.std_mode == "channel":
            self.register_buffer("std_scale", torch.ones(1, self.z_channels, 1, 1), persistent=False)
        else:
            self.register_buffer("std_scale", torch.ones(1, 1, 1, 1), persistent=False)

        self.std_mode = cfg.std_mode

    @torch.no_grad()
    def encode_rgb_frozen(self, I_rgb: Tensor) -> Tensor:
        return self.base_ae.encode(I_rgb)

    @torch.no_grad()
    def decode_rgb_frozen(self, z: Tensor) -> Tensor:
        return self.base_ae.decode(z)


    @torch.no_grad()
    def fill_rgb_with_alpha(self, Ic: Tensor, Ia: Tensor, iterations=64, kernel_size=13):
        mask = (Ia <= 0.01).expand_as(Ic)

        kernel = torch.ones(
            (3, 1, kernel_size, kernel_size),
            device=Ic.device,
            dtype=Ic.dtype
        ) / (kernel_size ** 2)

        filled = Ic.clone()
        for _ in range(iterations):
            blurred = torch.nn.functional.conv2d(
                filled, kernel, padding=kernel_size // 2, groups=3
            )
            if blurred.dtype != filled.dtype:
                blurred = blurred.to(filled.dtype)
            filled[mask] = blurred[mask]
        return filled

    def renorm_like(self, x_ref: torch.Tensor,
                    x_pred: torch.Tensor,
                    mode: str = "channel",     
                    p: int = 2,
                    min_scale: float = 1e-2,    
                    eps: float = 1e-8) -> torch.Tensor:
        if mode == "global":
            ref = x_ref.flatten(1).norm(p=p, dim=1, keepdim=True).view(-1, 1, 1, 1)
            pred = x_pred.flatten(1).norm(p=p, dim=1, keepdim=True).view(-1, 1, 1, 1)
            scale = (ref / (pred + eps)).clamp(min=min_scale, max=1.0)
            return x_pred * scale
        elif mode == "channel":
            ref = x_ref.norm(p=p, dim=(2,3), keepdim=True)
            pred = x_pred.norm(p=p, dim=(2,3), keepdim=True)
            scale = (ref / (pred + eps)).clamp(min=min_scale, max=1.0)
            return x_pred * scale
        elif mode.lower() in ("", "none", "null"):
            return x_pred
        else:
            raise NotImplementedError(f"{mode} is not supported")


    def forward(
        self,
        Ic: Tensor, 
        Ia: Tensor, 
        *, return_intermediates: bool = True,
    ):
        Ic = self.fill_rgb_with_alpha(Ic, Ia)
        B, _, H, W = Ic.shape
        I_pm = Ic * Ia  
        with torch.no_grad():
            x = self.encode_rgb_frozen(Ic)

        Hx, Wx = x.shape[-2], x.shape[-1]

        x_eps = self.offset_encoder(Ic, Ia, target_hw=(Hx, Wx))
        x_eps = x_eps.to(dtype=x.dtype)

        with torch.no_grad():
            _, logvar = torch.chunk(self.base_ae.encoder(Ic), 2, dim=1)
            x_std = torch.exp(0.5 * logvar)
            x_std = (self.base_ae.scale_factor * x_std).to(dtype=x.dtype)

        std_est = x_std
        x_a = x + self.lambda_offset * x_std * x_eps
        x_a = self.renorm_like(x_ref=x, x_pred=x_a, mode="channel", p=2, min_scale=1e-2, eps=1e-8)

        with torch.no_grad():
            hat_I_a = self.decode_rgb_frozen(x_a) 
        rgba_recon = self.rgba_decoder(hat_I_a, x_a)

        if return_intermediates:
            return rgba_recon, {
                "I_pm": Ic, "x": x, "x_a": x_a, "x_eps": x_eps,
                "std_est": std_est, "hat_I_a": hat_I_a,
            }
        else:
            return rgba_recon
