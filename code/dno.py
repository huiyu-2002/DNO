"""Decoupled neural operator used for the 128³ Rayleigh–Taylor experiment."""

import torch
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import nn
from torch.nn import functional as F


def kernel_grid(n, device):
    """Relative offsets and pair indices on the unit cube (periodic in x and y)."""
    i = torch.arange(n, device=device)
    periodic = torch.where(i <= n // 2, i, i - n).float()[:, None] / n
    vertical = torch.arange(1 - n, n, device=device).float()[:, None] / n
    distance = i[:, None] - i[None, :]
    wrapped = distance % n
    return (periodic, periodic, vertical), (wrapped, wrapped, distance + n - 1)


class MLP(nn.Module):
    def __init__(self, widths, bias=True):
        super().__init__()
        layers = []
        for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(inputs, outputs, bias=bias))
            if index < len(widths) - 2:
                # Identity preserves the layer numbering of the saved checkpoint.
                layers.extend([nn.GELU(), nn.Identity()])
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class AxialBlock(nn.Module):
    def __init__(self, width, heads, head_dim):
        super().__init__()
        self.heads = heads
        channels = heads * head_dim
        self.to_v_x = nn.Linear(width, channels, bias=False)
        self.to_v_y = nn.Linear(width, channels, bias=False)
        self.to_v_z = nn.Linear(width, channels, bias=False)
        self.to_out = nn.Sequential(MLP([3 * channels, width, width], bias=False))

    def split_heads(self, field):
        return rearrange(field, "b x y z (h c) -> b h x y z c", h=self.heads)

    def forward(self, field, kernels, indices):
        kx, ky, kz = (k[:, index] for k, index in zip(kernels, indices))
        vx = torch.einsum("hij,bhjmsc->bhimsc", kx, self.split_heads(self.to_v_x(field)))
        vy = torch.einsum("hlm,bhimsc->bhilsc", ky, self.split_heads(self.to_v_y(field)))
        vz = torch.einsum("hrs,bhilsc->bhilrc", kz, self.split_heads(self.to_v_z(field)))
        combined = torch.cat([vx, vy, vz], dim=-1)
        return self.to_out(rearrange(combined, "b h x y z c -> b x y z (h c)"))


class DecoupledOperator(nn.Module):
    def __init__(self, width, heads=10, head_dim=8, depth=5):
        super().__init__()
        self.heads = heads
        self.depth = depth
        sizes = [1, 256, 256, 256, heads * depth]
        self.x_to_kernel = MLP(sizes)
        self.y_to_kernel = MLP(sizes)
        self.z_to_kernel = MLP(sizes)
        self.lam_x = nn.Parameter(torch.full((heads * depth,), 100.0))
        self.lam_y = nn.Parameter(torch.full((heads * depth,), 100.0))
        self.lam_z = nn.Parameter(torch.full((heads * depth,), 100.0))
        self.layers = nn.ModuleList(AxialBlock(width, heads, head_dim) for _ in range(depth))

    def forward(self, field, grid):
        offsets, indices = grid
        networks = (self.x_to_kernel, self.y_to_kernel, self.z_to_kernel)
        decay = (self.lam_x, self.lam_y, self.lam_z)
        kernels = []
        for net, rate, offset in zip(networks, decay, offsets):
            values = net(offset) / (F.softplus(rate) + 1e-8) ** offset.abs()
            kernels.append(rearrange(values, "i (h d) -> h i d", h=self.heads))

        for i, layer in enumerate(self.layers):
            field = field + layer(field, [k[..., i] for k in kernels], indices) / self.depth
        return field


class DNO(nn.Module):
    """Advance one normalized (density, u_x, u_y, u_z) field by one snapshot."""

    def __init__(self):
        super().__init__()
        width = 72
        self.to_in = nn.Sequential(
            nn.Conv2d(4, width // 2, 1), nn.GELU(),
            nn.Conv2d(width // 2, width, 1, bias=False),
        )
        self.encoder = DecoupledOperator(width)
        self.simple_to_out = nn.Sequential(
            Rearrange("b x y z c -> b c (x y z)"),
            nn.Conv1d(width, width // 2, 1, bias=False), nn.GELU(),
            nn.Conv1d(width // 2, 4, 1),
        )

    def forward(self, state, grid):
        _, nx, ny, nz, _ = state.shape
        field = self.to_in(rearrange(state, "b x y z c -> b c 1 (x y z)"))
        field = rearrange(field, "b c 1 (x y z) -> b x y z c", x=nx, y=ny, z=nz)
        result = self.simple_to_out(self.encoder(field, grid))
        return rearrange(result, "b c (x y z) -> b x y z c", x=nx, y=ny, z=nz)
