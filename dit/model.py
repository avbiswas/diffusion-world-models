"""World-model DiT: diffusers' SkyReels-V2 transformer, configured tiny, plus per-frame actions.

Backbone (library): SkyReelsV2Transformer3DModel — Wan-2.1-style blocks (3D self-attention with
RoPE + QK-norm, adaLN-zero modulation, cross-attention), with diffusion forcing: every frame has
its own noise level and attention is block-causal over time (num_frame_per_block frames per block).

Our additions (small):
  * ActionEmbed: per-frame controller state -> vector added to that frame's timestep embedding,
    re-run through the library's own modulation MLP (exactly where DiT injects class labels).
    Zero-initialised, so with actions disabled or zeroed the model is the unconditional one.
  * a learned "null" cross-attention token: the backbone expects text tokens; we have none.
  * AnchorEncoder (optional): a real future frame ("go here") as cross-attention tokens. The
    anchor latent is patchified like the video (2x2 -> 9x16 = 144 tokens), gets a 2D position
    embedding and an embedding of how many frames ahead of the window's last frame it sits.
    These tokens take the place of the text prompt; a dropped anchor is a learned null image.
    Attention stays block-causal over the video: the anchor is conditioning, not a frame.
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


class AnchorEncoder(nn.Module):
    def __init__(self, in_ch, dim, hw=(9, 16), max_ahead=64):
        super().__init__()
        self.patch = nn.Conv2d(in_ch, dim, 2, 2)
        self.pos = nn.Parameter(torch.randn(1, hw[0] * hw[1], dim) * 0.02)
        self.ahead = nn.Embedding(max_ahead + 1, dim)
        self.null = nn.Parameter(torch.zeros(1, in_ch, hw[0] * 2, hw[1] * 2))
        self.max_ahead = max_ahead

    def forward(self, z, ahead, drop=None):
        """z: [B, C, H, W] anchor latent; ahead: [B] long frames after the window's last frame;
        drop: [B] bool -> null anchor. Returns [B, 144, dim] tokens."""
        if drop is not None:
            z = torch.where(drop[:, None, None, None], self.null.expand_as(z), z)
            ahead = torch.where(drop, torch.zeros_like(ahead), ahead)
        tok = self.patch(z).flatten(2).transpose(1, 2) + self.pos
        return tok + self.ahead(ahead.clamp(0, self.max_ahead))[:, None]


class WorldDiT(nn.Module):
    def __init__(self, use_actions=False, use_anchor=False, anchor_max_ahead=64, **cfg):
        super().__init__()
        if use_anchor:
            cfg.setdefault("text_dim", 256)      # anchor tokens carry a whole frame: wider than the null token
        self.cfg = {**DEFAULT, **cfg}
        self.backbone = SkyReelsV2Transformer3DModel(**self.cfg)
        dim = self.cfg["num_attention_heads"] * self.cfg["attention_head_dim"]
        self.use_actions = use_actions
        self.action_embed = ActionEmbed(len(ACTION_KEYS), dim)
        self.null_ctx = nn.Parameter(torch.zeros(1, 1, self.cfg["text_dim"]))
        self.use_anchor = use_anchor
        self.anchor_max_ahead = anchor_max_ahead
        if use_anchor:
            self.anchor_embed = AnchorEncoder(self.cfg["in_channels"], self.cfg["text_dim"],
                                              max_ahead=anchor_max_ahead)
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

    def forward(self, x, t, actions=None, drop_actions=None, anchor=None, ahead=None, drop_anchor=None):
        """x: [B, C, F, H, W] noisy latents; t: [B, F] noise level in [0, 1] per frame;
        actions: [B, F, 5] or None; anchor: [B, C, H, W] future frame latent, ahead: [B] frames past
        the window's last frame (anchor=None on an anchor model -> null anchor).
        Returns predicted velocity (noise - data), same shape as x."""
        B = x.shape[0]
        ctx = self.null_ctx.expand(B, -1, -1)
        if self.use_anchor:
            if anchor is None:
                anchor = torch.zeros(B, *x.shape[1:2], *x.shape[3:], device=x.device, dtype=x.dtype)
                ahead = torch.zeros(B, dtype=torch.long, device=x.device)
                drop_anchor = torch.ones(B, dtype=torch.bool, device=x.device)
            ctx = torch.cat([ctx, self.anchor_embed(anchor, ahead, drop_anchor).to(ctx.dtype)], 1)
        self._a = self.action_embed(actions, drop_actions) if (self.use_actions and actions is not None) else None
        try:
            out = self.backbone(x, t * 1000.0, ctx,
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
    m = WorldDiT(use_anchor=True)
    z, k = torch.randn(2, 8, 18, 32), torch.tensor([3, 20])
    y2, y3 = m(x, t, anchor=z, ahead=k), m(x, t)
    print(f"anchor model params {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M  out {tuple(y2.shape)}  "
          f"anchor vs null differ {float((y2 - y3).abs().max()):.2e}")
