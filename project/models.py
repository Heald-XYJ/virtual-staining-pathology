"""Models: pix2pix U-Net generator + 70x70 PatchGAN discriminator.

Generator downsamples 4 times (input side must be a multiple of 16) and upsamples
4 times, concatenating skips at every level plus the raw input at full resolution.
"""
import torch
import torch.nn as nn


def norm_layer(ch, kind="instance"):
    if kind == "instance":
        return nn.InstanceNorm2d(ch, affine=True)
    if kind == "batch":
        return nn.BatchNorm2d(ch)
    return nn.Identity()


class _Down(nn.Module):
    def __init__(self, cin, cout, norm="instance", use_norm=True):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 4, 2, 1, bias=not use_norm),
            norm_layer(cout, norm) if use_norm else nn.Identity(),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class _Up(nn.Module):
    def __init__(self, cin, cout, norm="instance", dropout=0.0):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False),
            norm_layer(cout, norm),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class UNetGenerator(nn.Module):
    def __init__(self, in_nc=3, out_nc=3, base=64, norm="instance", dropout=0.5):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8

        self.e1 = _Down(in_nc, c1, norm, use_norm=False)
        self.e2 = _Down(c1, c2, norm)
        self.e3 = _Down(c2, c3, norm)
        self.e4 = _Down(c3, c4, norm)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(c4, c4, 3, 1, 1, bias=False), norm_layer(c4, norm), nn.ReLU(inplace=True))

        self.d4 = _Up(c4, c3, norm, dropout)
        self.d3 = _Up(c4, c2, norm, dropout)
        self.d2 = _Up(c3, c1, norm)
        self.d1 = _Up(c2, base, norm)
        self.out = nn.Sequential(nn.Conv2d(base + in_nc, out_nc, 3, 1, 1), nn.Tanh())

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        b = self.bottleneck(e4)

        d4 = self.d4(b)
        d4 = torch.cat([d4, e3], dim=1)
        d3 = self.d3(d4)
        d3 = torch.cat([d3, e2], dim=1)
        d2 = self.d2(d3)
        d2 = torch.cat([d2, e1], dim=1)
        d1 = self.d1(d2)
        d1 = torch.cat([d1, x], dim=1)
        return self.out(d1)


class PatchDiscriminator(nn.Module):
    """Conditional PatchGAN (70x70 receptive field) over [input, target] pairs."""

    def __init__(self, in_nc=3, base=64, n_layers=3, norm="instance"):
        super().__init__()
        layers = [nn.Conv2d(in_nc * 2, base, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True)]
        ch = base
        for i in range(1, n_layers + 1):
            cout = min(base * (2 ** i), 512)
            stride = 2 if i < n_layers else 1
            layers += [
                nn.Conv2d(ch, cout, 4, stride, 1, bias=False),
                norm_layer(cout, norm),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            ch = cout
        layers.append(nn.Conv2d(ch, 1, 4, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, cond, img):
        return self.net(torch.cat([cond, img], dim=1))


def build_generator(base=64, norm="instance", dropout=0.5):
    return UNetGenerator(3, 3, base=base, norm=norm, dropout=dropout)


def build_discriminator(base=64, n_layers=3, norm="instance"):
    return PatchDiscriminator(3, base=base, n_layers=n_layers, norm=norm)
