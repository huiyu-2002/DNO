"""Render the full-grid density isosurface using the camera and height scale of Fig. 4c."""

import itertools
import os
import tempfile
from ctypes import CDLL, RTLD_GLOBAL
from ctypes.util import find_library
from pathlib import Path

import numpy as np
import pyvista as pv
from matplotlib import colormaps, get_data_path
from matplotlib.colors import ListedColormap
from PIL import Image, ImageDraw, ImageFont

# Square-root colour spacing resolves small height differences near z = 0.5.
t = np.linspace(-1, 1, 1025)
HEIGHT = ListedColormap(colormaps["PuOr_r"](0.5 + 0.5 * np.sign(t) * np.sqrt(abs(t))))
VIEW = 590
ORIGIN = (25, 56)
SCALE = 0.75
AZ, EL = np.deg2rad([-55, 22])
DIRECTION = np.array([np.cos(AZ) * np.cos(EL), np.sin(AZ) * np.cos(EL), np.sin(EL)])


def font(size, bold=False):
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / filename), size)


def cube_overlay():
    right = np.array([-np.sin(AZ), np.cos(AZ), 0])
    up = np.cross(DIRECTION, right)
    vertices = np.array(list(itertools.product((0.0, 1.0), repeat=3)))
    canvas = Image.new("RGBA", (3 * VIEW, 3 * VIEW))
    draw = ImageDraw.Draw(canvas)
    for a, b in itertools.combinations(vertices, 2):
        if np.count_nonzero(a != b) == 1:
            points = np.stack([a, b]) - 0.5
            xy = (0.5 + points @ np.stack([right, -up], axis=1) / (2 * SCALE)) * canvas.width
            draw.line([tuple(p) for p in xy], fill=(182, 182, 182, 255), width=4)
    return canvas.resize((VIEW, VIEW), Image.Resampling.LANCZOS)


def frame_template(label):
    frame = Image.new("RGB", (640, 712), "white")
    draw = ImageDraw.Draw(frame)
    draw.text((30, 32), f"DNO  ·  {label}", font=font(30, True), fill="#171717", anchor="lm")
    draw.text((31, 677), "Interface height z", font=font(22), fill="#202020", anchor="lm")
    left, right, top, bottom = 262, 589, 658, 672
    colors = HEIGHT(np.linspace(0, 1, right - left + 1), bytes=True)[:, :3]
    frame.paste(Image.fromarray(colors[None]).resize((len(colors), bottom - top + 1)), (left, top))
    for x, direction, color in [(left, -1, colors[0]), (right, 1, colors[-1])]:
        draw.polygon([(x, top), (x, bottom), (x + direction * 12, (top + bottom) // 2)],
                     fill=tuple(map(int, color)))
    for value in (0.25, 0.50, 0.75):
        x = round(left + (right - left) * (value - 0.25) / 0.50)
        draw.line((x, bottom + 1, x, bottom + 5), fill="#333333")
        draw.text((x, bottom + 8), f"{value:.2f}", font=font(18), fill="#333333", anchor="mt")
    return frame


def save_animation(densities, times, label, output):
    mesa = find_library("OSMesa")
    if mesa and "VTK_DEFAULT_OPENGL_WINDOW" not in os.environ:
        # Load the Mesa symbols before VTK creates the off-screen context.
        try:
            CDLL(mesa, mode=RTLD_GLOBAL)
        except OSError:
            pass  # Allow VTK to select another installed backend.
        else:
            os.environ["VTK_DEFAULT_OPENGL_WINDOW"] = "vtkOSOpenGLRenderWindow"
    base, edges = frame_template(label), cube_overlay()
    step_font, time_font = font(20, True), font(18)
    plot = pv.Plotter(off_screen=True, window_size=(2 * VIEW, 2 * VIEW))
    plot.set_background("white")
    plot.camera_position = [(0.5 + 3 * DIRECTION).tolist(), [0.5] * 3, [0, 0, 1]]
    plot.camera.parallel_projection = True
    plot.camera.parallel_scale = SCALE
    frames = []
    try:
        for step, (rho, sim_time) in enumerate(zip(densities, times, strict=True)):
            if not np.isfinite(rho).all():
                raise ValueError(f"Nonfinite density at step {step}")
            grid = pv.ImageData(dimensions=rho.shape, spacing=tuple(1 / (n - 1) for n in rho.shape))
            grid["density"] = rho.ravel(order="F")
            surface = grid.contour([0.8], scalars="density", method="contour")
            if not surface.n_points:
                raise ValueError(f"Empty density interface at step {step}")
            surface["height"] = surface.points[:, 2]
            plot.add_mesh(surface, name="interface", scalars="height", cmap=HEIGHT,
                          clim=(0.25, 0.75), smooth_shading=True, show_scalar_bar=False,
                          ambient=0.4, diffuse=0.6, specular=0.05, specular_power=20,
                          reset_camera=False, render=False)
            plot.render()
            view = Image.fromarray(plot.screenshot(transparent_background=False))
            frame = base.copy()
            frame.paste(view.resize((VIEW, VIEW), Image.Resampling.LANCZOS), ORIGIN)
            frame.paste(edges, ORIGIN, edges)
            draw = ImageDraw.Draw(frame)
            draw.text((609, 19), f"Step {step} / {len(times) - 1}", font=step_font, fill="#272727", anchor="rm")
            draw.text((609, 43), f"t = {sim_time:.2f}", font=time_font, fill="#484848", anchor="rm")
            frames.append(frame.quantize(colors=256))
    finally:
        plot.close()

    end = times[-1] + np.median(np.diff(times))
    # Round cumulative playback times to GIF centiseconds to avoid timing drift.
    delays = (10 * np.diff(np.rint(1000 * np.append(times, end) / end).astype(int))).tolist()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".gif", delete=False) as temp:
        partial = Path(temp.name)
    try:
        frames[0].save(partial, save_all=True, append_images=frames[1:], duration=delays, loop=0)
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
