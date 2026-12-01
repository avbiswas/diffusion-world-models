"""World-model DiT: diffusers' SkyReels-V2 transformer, configured tiny, plus per-frame actions.

Backbone (library): SkyReelsV2Transformer3DModel — Wan-2.1-style blocks (3D self-attention with
RoPE + QK-norm, adaLN-zero modulation, cross-attention), with diffusion forcing: every frame has
its own noise level and attention is block-causal over time (num_frame_per_block frames per block).

Our additions (small):
  * ActionEmbed: per-frame controller state -> vector added to that frame's timestep embedding,
    re-run through the library's own modulation MLP (exactly where DiT injects class labels).
    Zero-initialised, so with actions disabled or zeroed the model is the unconditional one.
  * a learned "null" cross-attention token: the backbone expects text tokens; we have none.
"""
import torch
import torch.nn as nn
from diffusers import SkyReelsV2Transformer3DModel

ACTION_KEYS = ["throttle", "brake", "steer", "camera_x", "camera_y"]

DEFAULT = dict(
    patch_size=(1, 2, 2), num_attention_heads=6, attention_head_dim=64,
    in_channels=8, out_channels=8, text_dim=64, freq_dim=256, ffn_dim=1536,
    num_layers=8, rope_max_seq_len=256, num_frame_per_block=4,
)


class ActionEmbed(nn.Module):
    def __init__(self, a_dim, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(a_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.null = nn.Parameter(torch.zeros(a_dim))  # used when an action is dropped (for CFG)

    def forward(self, a, drop=None):
        if drop is not None:  # drop: [B] bool -> replace that sample's actions with the null vector
            a = torch.where(drop[:, None, None], self.null.expand_as(a), a)
        return self.net(a)


class WorldDiT(nn.Module):
    def __init__(self, use_actions=False, **cfg):
        super().__init__()
        self.cfg = {**DEFAULT, **cfg}
        self.backbone = SkyReelsV2Transformer3DModel(**self.cfg)
        dim = self.cfg["num_attention_heads"] * self.cfg["attention_head_dim"]
        self.use_actions = use_actions
        self.action_embed = ActionEmbed(len(ACTION_KEYS), dim)
        self.null_ctx = nn.Parameter(torch.zeros(1, 1, self.cfg["text_dim"]))
        self._a = None
        emb = self.backbone.condition_embedder
        emb.register_forward_hook(self._inject_actions)

    def _inject_actions(self, mod, inputs, outputs):
        if self._a is None:
            return outputs
        temb, tproj, ctx, img = outputs
        temb = temb + self._a.to(temb.dtype)               # [B, F, dim]
        tproj = mod.time_proj(mod.act_fn(temb))             # library's own adaLN MLP
        return temb, tproj, ctx, img

    def forward(self, x, t, actions=None, drop_actions=None):
        """x: [B, C, F, H, W] noisy latents; t: [B, F] noise level in [0, 1] per frame;
        actions: [B, F, 5] or None. Returns predicted velocity (noise - data), same shape as x."""
        B = x.shape[0]
        self._a = self.action_embed(actions, drop_actions) if (self.use_actions and actions is not None) else None
        try:
            out = self.backbone(x, t * 1000.0, self.null_ctx.expand(B, -1, -1),
                                enable_diffusion_forcing=True, return_dict=False)[0]
        finally:
            self._a = None
        return out


if __name__ == "__main__":
    m = WorldDiT(use_actions=True)
    n = sum(p.numel() for p in m.parameters()) / 1e6
    x, t, a = torch.randn(2, 8, 24, 18, 32), torch.rand(2, 24), torch.randn(2, 24, 5)
    y0 = m(x, t, None)
    y1 = m(x, t, a)
    print(f"params {n:.1f}M  out {tuple(y1.shape)}  zero-init action effect {float((y1 - y0).abs().max()):.2e}")
