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
    anchor_mode="concat" (image-to-video style, as in SVD / Wan-I2V): the anchor latent is instead
    stacked onto every frame as extra input channels (+ a presence mask channel), so each patch sees
    the anchor at its own location; each frame's distance to the anchor is embedded and added to
    its timestep embedding (the same path as actions). Cross-attention cannot align positions here:
    video tokens only get RoPE inside self-attention.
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
    def __init__(self, use_actions=False, use_anchor=False, anchor_max_ahead=64, anchor_mode="xattn",
                 anchor_slots=3, **cfg):
        super().__init__()
        self.anchor_mode = anchor_mode if use_anchor else None
        self.anchor_slots = anchor_slots if self.anchor_mode == "multi" else 1
        if self.anchor_mode == "multi":
            lat = cfg.get("out_channels", DEFAULT["out_channels"])
            cfg.setdefault("in_channels", lat + anchor_slots * (lat + 1))   # noisy | K x (anchor, mask)
        if self.anchor_mode == "xattn":
            cfg.setdefault("text_dim", 256)      # anchor tokens carry a whole frame: wider than the null token
        if self.anchor_mode == "concat":
            lat = cfg.get("out_channels", DEFAULT["out_channels"])
            cfg.setdefault("in_channels", 2 * lat + 1)   # noisy frame | anchor | presence mask
        self.cfg = {**DEFAULT, **cfg}
        self.backbone = SkyReelsV2Transformer3DModel(**self.cfg)
        dim = self.cfg["num_attention_heads"] * self.cfg["attention_head_dim"]
        self.use_actions = use_actions
        self.action_embed = ActionEmbed(len(ACTION_KEYS), dim)
        self.null_ctx = nn.Parameter(torch.zeros(1, 1, self.cfg["text_dim"]))
        self.use_anchor = use_anchor
        self.anchor_max_ahead = anchor_max_ahead
        if self.anchor_mode == "xattn":
            self.anchor_embed = AnchorEncoder(self.cfg["in_channels"], self.cfg["text_dim"],
                                              max_ahead=anchor_max_ahead)
        if self.anchor_mode == "concat":
            self.ahead_embed = nn.Sequential(nn.Embedding(anchor_max_ahead + 64 + 1, dim), nn.SiLU(), nn.Linear(dim, dim))
            nn.init.zeros_(self.ahead_embed[-1].weight); nn.init.zeros_(self.ahead_embed[-1].bias)
        if self.anchor_mode == "multi":
            # per-frame signed distance to each anchor (negative = anchor is earlier in the window)
            self.dist_off = 64
            self.dist_embed = nn.Embedding(anchor_max_ahead + 2 * self.dist_off + 1, dim)
            self.slot_embed = nn.Parameter(torch.zeros(anchor_slots, dim))
            self.dist_mlp = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim))
            nn.init.zeros_(self.dist_mlp[-1].weight); nn.init.zeros_(self.dist_mlp[-1].bias)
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
        extra = None
        if self.anchor_mode == "concat":
            Fn = x.shape[2]
            if anchor is None:
                cond = torch.zeros(B, x.shape[1] + 1, Fn, *x.shape[3:], device=x.device, dtype=x.dtype)
                extra = None
            else:
                keep = torch.ones(B, device=x.device, dtype=x.dtype)
                if drop_anchor is not None:
                    keep = (~drop_anchor).to(x.dtype)
                z = anchor.to(x.dtype) * keep[:, None, None, None]
                mask = keep[:, None, None, None, None].expand(B, 1, Fn, *x.shape[3:])
                cond = torch.cat([z[:, :, None].expand(-1, -1, Fn, -1, -1), mask], 1)
                # per-frame distance to the anchor: frame f is (Fn-1-f) + ahead frames away
                dist = ahead[:, None] + torch.arange(Fn - 1, -1, -1, device=x.device)[None]
                dist = dist.clamp(0, self.ahead_embed[0].num_embeddings - 1)
                extra = self.ahead_embed(dist) * keep[:, None, None]
            x = torch.cat([x, cond], 1)
        if self.anchor_mode == "multi":
            # anchor: [B, K, C, H, W]; ahead: [B, K] signed frames past the window's last frame
            # (>= -(F-1)); drop_anchor: [B, K] bool. anchor=None -> all slots empty.
            Fn, K = x.shape[2], self.anchor_slots
            if anchor is None:
                cond = torch.zeros(B, K * (x.shape[1] + 1), Fn, *x.shape[3:], device=x.device, dtype=x.dtype)
            else:
                keep = torch.ones(B, K, device=x.device, dtype=x.dtype)
                if drop_anchor is not None:
                    keep = (~drop_anchor).to(x.dtype)
                parts, extra = [], 0
                back = torch.arange(Fn - 1, -1, -1, device=x.device)[None]
                for k in range(K):
                    kk = keep[:, k]
                    z = anchor[:, k].to(x.dtype) * kk[:, None, None, None]
                    parts += [z[:, :, None].expand(-1, -1, Fn, -1, -1),
                              kk[:, None, None, None, None].expand(B, 1, Fn, *x.shape[3:])]
                    dist = (ahead[:, k:k + 1] + back + self.dist_off).clamp(0, self.dist_embed.num_embeddings - 1)
                    extra = extra + self.dist_mlp(self.dist_embed(dist) + self.slot_embed[k]) * kk[:, None, None]
                cond = torch.cat(parts, 1)
            x = torch.cat([x, cond], 1)
        if self.anchor_mode == "xattn":
            if anchor is None:
                anchor = torch.zeros(B, *x.shape[1:2], *x.shape[3:], device=x.device, dtype=x.dtype)
                ahead = torch.zeros(B, dtype=torch.long, device=x.device)
                drop_anchor = torch.ones(B, dtype=torch.bool, device=x.device)
            ctx = torch.cat([ctx, self.anchor_embed(anchor, ahead, drop_anchor).to(ctx.dtype)], 1)
        self._a = self.action_embed(actions, drop_actions) if (self.use_actions and actions is not None) else None
        if extra is not None:
            self._a = extra if self._a is None else self._a + extra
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
    z, k = torch.randn(2, 8, 18, 32), torch.tensor([3, 20])
    for mode in ("xattn", "concat", "multi"):
        m = WorldDiT(use_anchor=True, anchor_mode=mode)
        zz, kk = (z[:, None].repeat(1, 3, 1, 1, 1), torch.tensor([[-2, 6, 15], [0, 9, 20]])) if mode == "multi" else (z, k)
        with torch.no_grad():
            y2, y3 = m(x, t, anchor=zz, ahead=kk), m(x, t)
        print(f"anchor[{mode}] params {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M  out {tuple(y2.shape)}  "
              f"anchor vs null differ {float((y2 - y3).abs().max()):.2e}")
