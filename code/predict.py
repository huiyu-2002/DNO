"""Generate a DNO density-interface GIF from a single physical flow field."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dno import DNO, kernel_grid
from render import save_animation

ROOT = Path(__file__).resolve().parents[1]
# The Well's RT field statistics, in density, x-, y-, z-velocity order.
MEAN = torch.tensor([0.77363, -6.0036e-6, -1.6880e-5, -4.4674e-6])
STD = torch.tensor([0.26884, 8.2252e-3, 8.1858e-3, 1.3937e-2])


# Use the same PyTorch evaluation mode as the paper for the 90-step rollout.
@torch.no_grad()
def density_frames(initial, steps, device):
    model = DNO()
    model.load_state_dict(torch.load(ROOT / "weights/dno_rt.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()
    grid = kernel_grid(initial.shape[0], device)
    state = ((torch.from_numpy(initial) - MEAN) / STD).unsqueeze(0).to(device)
    yield initial[..., 0]
    for _ in range(steps):
        # Match the contiguous next-step input used by the one-frame rollout window.
        state = model(state, grid).contiguous()
        yield (state[0, ..., 0].cpu() * STD[0] + MEAN[0]).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path,
                        help="initial flow field from data/ (Training.npz, Traj1.npz, Traj2.npz or Traj3.npz)")
    parser.add_argument("--output", type=Path, help="default: outputs/DNO_<input stem>.gif")
    parser.add_argument("--steps", type=int, default=90, help="number of predicted steps (1–90)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not 1 <= args.steps <= 90:
        parser.error("--steps must be between 1 and 90")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    output = args.output or ROOT / "outputs" / f"DNO_{args.input.stem}.gif"
    if output.suffix.lower() != ".gif":
        parser.error("--output must name a .gif file")

    with np.load(args.input, allow_pickle=False) as data:
        initial, times = data["state"], data["times"]
    if initial.shape != (128, 128, 128, 4) or initial.dtype != np.float32 or not np.isfinite(initial).all():
        parser.error("state must be a finite float32 array of shape (128, 128, 128, 4)")
    if (times.shape != (91,) or times[0] != 0 or not np.isfinite(times).all()
            or not (np.diff(times) > 0).all()):
        parser.error("times must contain 91 increasing simulation timestamps starting at zero")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    frames = density_frames(initial, args.steps, torch.device(args.device))
    save_animation(frames, times[:args.steps + 1], args.input.stem, output)
    print(f"Wrote {output} ({args.steps + 1} frames)")


if __name__ == "__main__":
    main()
