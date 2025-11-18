from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .modules.layers import DoubleStreamBlock, EmbedND, LastLayer, MLPEmbedder, SingleStreamBlock, timestep_embedding


@dataclass
class FluxParams:
    in_channels: int
    vec_in_dim: int
    context_in_dim: int
    hidden_size: int
    mlp_ratio: float
    num_heads: int
    depth: int
    depth_single_blocks: int
    axes_dim: list[int]
    theta: int
    qkv_bias: bool
    guidance_embed: bool


class Flux(nn.Module):
    """
    Transformer model for flow matching on sequences.
    """
    _supports_gradient_checkpointing = True

    def __init__(self, params: FluxParams):
        super().__init__()

        self.params = params
        self.in_channels = params.in_channels
        self.out_channels = self.in_channels
        if params.hidden_size % params.num_heads != 0:
            raise ValueError(
                f"Hidden size {params.hidden_size} must be divisible by num_heads {params.num_heads}"
            )
        pe_dim = params.hidden_size // params.num_heads
        if sum(params.axes_dim) != pe_dim:
            raise ValueError(f"Got {params.axes_dim} but expected positional dim {pe_dim}")
        self.hidden_size = params.hidden_size
        self.num_heads = params.num_heads
        self.pe_embedder = EmbedND(dim=pe_dim, theta=params.theta, axes_dim=params.axes_dim)
        self.img_in = nn.Linear(self.in_channels, self.hidden_size, bias=True)
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=self.hidden_size)
        self.vector_in = MLPEmbedder(params.vec_in_dim, self.hidden_size)
        self.guidance_in = (
            MLPEmbedder(in_dim=256, hidden_dim=self.hidden_size) if params.guidance_embed else nn.Identity()
        )
        self.txt_in = nn.Linear(params.context_in_dim, self.hidden_size)

        self.double_blocks = nn.ModuleList(
            [
                DoubleStreamBlock(
                    self.hidden_size,
                    self.num_heads,
                    mlp_ratio=params.mlp_ratio,
                    qkv_bias=params.qkv_bias,
                )
                for _ in range(params.depth)
            ]
        )

        self.single_blocks = nn.ModuleList(
            [
                SingleStreamBlock(self.hidden_size, self.num_heads, mlp_ratio=params.mlp_ratio)
                for _ in range(params.depth_single_blocks)
            ]
        )

        self.final_layer = LastLayer(self.hidden_size, 1, self.out_channels)
        self.gradient_checkpointing = False
        

    def _set_gradient_checkpointing(self, module, value=False):
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = value

    @property
    def attn_processors(self):
        # set recursively
        processors = {}  # type: dict[str, nn.Module]

        def fn_recursive_add_processors(name: str, module: torch.nn.Module, processors):
            if hasattr(module, "set_processor"):
                processors[f"{name}.processor"] = module.processor

            for sub_name, child in module.named_children():
                fn_recursive_add_processors(f"{name}.{sub_name}", child, processors)

            return processors

        for name, module in self.named_children():
            fn_recursive_add_processors(name, module, processors)

        return processors

    def set_attn_processor(self, processor):
        r"""
        Sets the attention processor to use to compute attention.

        Parameters:
            processor (`dict` of `AttentionProcessor` or only `AttentionProcessor`):
                The instantiated processor class or a dictionary of processor classes that will be set as the processor
                for **all** `Attention` layers.

                If `processor` is a dict, the key needs to define the path to the corresponding cross attention
                processor. This is strongly recommended when setting trainable attention processors.

        """
        count = len(self.attn_processors.keys())

        if isinstance(processor, dict) and len(processor) != count:
            raise ValueError(
                f"A dict of processors was passed, but the number of processors {len(processor)} does not match the"
                f" number of attention layers: {count}. Please make sure to pass {count} processor classes."
            )

        def fn_recursive_attn_processor(name: str, module: torch.nn.Module, processor):
            if hasattr(module, "set_processor"):
                if not isinstance(processor, dict):
                    module.set_processor(processor)
                else:
                    module.set_processor(processor.pop(f"{name}.processor"))

            for sub_name, child in module.named_children():
                fn_recursive_attn_processor(f"{name}.{sub_name}", child, processor)

        for name, module in self.named_children():
            fn_recursive_attn_processor(name, module, processor)

    def forward(
        self,
        bg: Tensor, bg_ids: Tensor,         # 背景图 latent tokens: [B, Tb, C*4], ids: [B, Tb, 3] (long)
        fg: Tensor, fg_ids: Tensor,         # 前景图 latent tokens
        txt: Tensor, txt_ids: Tensor,       # 文本 tokens: [B, Lt, D_ctx], ids: [B, Lt, 3] (long, 0维为TYPE_TEXT)
        timesteps: Tensor, y: Tensor,
        guidance: Tensor | None = None,
        cond_img: Tensor | None = None, cond_img_ids: Tensor | None = None,  # 条件图像 tokens
        fg_mask: Tensor | list[Tensor] | None = None,
        fg_mask_ids: Tensor | list[Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:             # 返回 (bg_out, fg_out)
        if bg.ndim != 3 or fg.ndim != 3 or txt.ndim != 3:
            raise ValueError("bg, fg, txt must all have 3 dims [B, T, C].")

        bg_e = self.img_in(bg)
        fg_e = self.img_in(fg)

        img = torch.cat((bg_e, fg_e), dim=1)
        len_bg, len_fg = bg_e.shape[1], fg_e.shape[1]
        img_end = len_bg + len_fg

        vec = self.time_in(timestep_embedding(timesteps, 256))
        if self.params.guidance_embed:
            if guidance is None:
                raise ValueError("Missing guidance for guidance-embedded model.")
            vec = vec + self.guidance_in(timestep_embedding(guidance, 256))
        vec = vec + self.vector_in(y)

        txt_e = self.txt_in(txt)

        ids = torch.cat((txt_ids, bg_ids, fg_ids), dim=1)

        ref_img_list, ref_img_ids_list = [], []
        if cond_img is not None:
            ref_img_list.append(cond_img)
            ref_img_ids_list.append(cond_img_ids)
        if fg_mask is not None:
            if isinstance(fg_mask, (list, tuple)):
                ref_img_list.extend(fg_mask)
                ref_img_ids_list.extend(fg_mask_ids)
            else:
                ref_img_list.append(fg_mask)
                ref_img_ids_list.append(fg_mask_ids)


        if len(ref_img_list) > 0:
            img = torch.cat([img, self.img_in(torch.cat(ref_img_list, dim=1))], dim=1)
            ids = torch.cat([ids] + ref_img_ids_list, dim=1)

        pe = self.pe_embedder(ids)


        for block in self.double_blocks:
            img, txt_e = block(img=img, txt=txt_e, vec=vec, pe=pe)


        x = torch.cat((txt_e, img), 1)
        for block in self.single_blocks:
            x = block(x, vec=vec, pe=pe)

        x = x[:, txt_e.shape[1]:, ...]
        x = x[:, :img_end, ...]   

        x = self.final_layer(x, vec) 
        bg_out = x[:, :len_bg, ...]
        fg_out = x[:, len_bg:len_bg + len_fg, ...]
        return bg_out, fg_out

  