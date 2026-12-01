"""Small convolutional VAE for 256x144 frames -> 8x32x18 latents (8x downsampling).

SD-style layout (ResNet blocks + GroupNorm + one mid attention block), scaled down.
Frames are encoded one at a time: the DiT handles time.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def norm(c):
    return nn.GroupNorm(min(32, c // 4), c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n1, self.c1 = norm(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = norm(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return self.skip(x) + h


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n, self.qkv, self.o = norm(c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, C, H * W).transpose(-1, -2).unbind(1)
        h = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        return x + self.o(h.transpose(-1, -2).reshape(B, C, H, W))


CH = (32, 64, 128, 256)  # light at full resolution, where convs are most expensive


class Encoder(nn.Module):
    def __init__(self, ch=CH, z=8):
        super().__init__()
        layers = [nn.Conv2d(3, ch[0], 3, padding=1)]
        for i in range(len(ch) - 1):
            layers += [ResBlock(ch[i], ch[i + 1]),
                       nn.Conv2d(ch[i + 1], ch[i + 1], 3, stride=2, padding=1)]
        layers += [ResBlock(ch[-1], ch[-1]), Attn(ch[-1]), ResBlock(ch[-1], ch[-1]),
                   norm(ch[-1]), nn.SiLU(), nn.Conv2d(ch[-1], 2 * z, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, ch=CH, z=8):
        super().__init__()
        ch = ch[::-1]
        layers = [nn.Conv2d(z, ch[0], 3, padding=1), ResBlock(ch[0], ch[0]), Attn(ch[0]),
                  ResBlock(ch[0], ch[0])]
        for i in range(len(ch) - 1):
            layers += [ResBlock(ch[i], ch[i + 1]), ResBlock(ch[i + 1], ch[i + 1]),
                       nn.Upsample(scale_factor=2, mode="nearest"),
                       nn.Conv2d(ch[i + 1], ch[i + 1], 3, padding=1)]
        layers += [norm(ch[-1]), nn.SiLU(), nn.Conv2d(ch[-1], 3, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class VAE(nn.Module):
    def __init__(self, ch=CH, z=8):
        super().__init__()
        self.enc, self.dec = Encoder(ch, z), Decoder(ch, z)
        self.z = z
        # set after training: latents * scale has ~unit std, which the DiT expects
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("shift", torch.tensor(0.0))

    def encode(self, x, sample=True):
        mean, logvar = self.enc(x).chunk(2, dim=1)
        logvar = logvar.clamp(-30, 20)
        z = mean + torch.randn_like(mean) * (0.5 * logvar).exp() if sample else mean
        return z, mean, logvar

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        z, mean, logvar = self.encode(x)
        return self.decode(z), mean, logvar

    # for the DiT: normalised latents in, frames out
    @torch.no_grad()
    def to_latent(self, x):
        return (self.encode(x, sample=False)[0] - self.shift) * self.scale

    @torch.no_grad()
    def from_latent(self, z):
        return self.decode(z / self.scale + self.shift)


class PatchDisc(nn.Module):
    """PatchGAN discriminator (optional; switched on late in training for sharper detail)."""
    def __init__(self, ch=64, n=3):
        super().__init__()
        layers, c = [nn.Conv2d(3, ch, 4, 2, 1), nn.LeakyReLU(0.2)], ch
        for i in range(1, n):
            layers += [nn.Conv2d(c, c * 2, 4, 2, 1), nn.GroupNorm(32, c * 2), nn.LeakyReLU(0.2)]
            c *= 2
        layers += [nn.Conv2d(c, 1, 4, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    m = VAE()
    n = lambda mod: sum(p.numel() for p in mod.parameters()) / 1e6
    x = torch.randn(2, 3, 144, 256)
    r, mean, _ = m(x)
    print(f"enc {n(m.enc):.1f}M  dec {n(m.dec):.1f}M  latent {tuple(mean.shape[1:])}  recon {tuple(r.shape[1:])}")
