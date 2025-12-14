import torch
import torch.nn as nn
import torch.nn.functional as F


class IdentityVAE(nn.Module):
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x / 0.5
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z * 0.5


class DummyUNet(nn.Module):
    def __init__(self, latent_channels=4):
        super().__init__()
        self.net = nn.Sequential(
        nn.Conv2d(latent_channels, 64, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 64, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, latent_channels, 3, padding=1),
        )
        self.time_mlp = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 64))


    def forward(self, x, t):
        te = self.time_mlp(t.unsqueeze(-1).float()) # (B, 64)
        h = self.net[0](x)
        h = self.net[1](h)
        # naive fuse time embedding by broadcasting
        te = te[:, :, None, None]
        h = h + te
        out = self.net[2:](h)
        return out



class DummyDiscriminator(nn.Module):
    def __init__(self, latent_dim: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
        nn.Linear(latent_dim, hidden),
        nn.LeakyReLU(0.2),
        nn.Linear(hidden, 1),
    )


    def forward(self, z, cond=None):
        return self.net(z).view(-1)