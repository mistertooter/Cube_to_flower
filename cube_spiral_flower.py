"""Render a cube → spiral → flower animation.

Install NumPy and Matplotlib with pip, install FFmpeg on your PATH, then run:
    python cube_spiral_flower.py
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

FPS = 30
DURATION = 14
SAMPLES = 96
PALETTE = LinearSegmentedColormap.from_list(
    "bloom", ["#54fafd", "#5888ff", "#a77cff", "#ff53bc", "#ff785a", "#ffe574"]
)

CORNERS = np.array([
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
]) * 0.92
EDGES = np.array([(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 5),
                  (2, 6), (3, 7), (4, 5), (5, 6), (6, 7), (7, 4)])
FACES = np.array([(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
                  (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
u = np.linspace(0, 1, SAMPLES)[None, :]
strand = np.arange(len(EDGES))[:, None]
cube = CORNERS[EDGES[:, :1]] * (1 - u[..., None]) + CORNERS[EDGES[:, 1:]] * u[..., None]

# Twelve adjoining sections of one continuous, widening helix.
progress = (strand + u) / len(EDGES)
angle = 3.4 * math.tau * progress
radius = 0.10 + 1.99 * progress
spiral = np.stack((radius * np.cos(angle), radius * np.sin(angle),
                   1.3 * (progress - 0.5)), axis=-1)

# Each helix section becomes a rounded petal with a raised midrib.
axis_angle = math.tau * strand / len(EDGES)
arch = np.sin(math.pi * u)
radial = 0.28 + arch ** 0.78 * (1.83 + 0.13 * np.cos(3 * axis_angle))
side = 0.49 * np.sin(math.tau * u) * arch ** 0.28
flower = np.stack((radial * np.cos(axis_angle) - side * np.sin(axis_angle),
                   radial * np.sin(axis_angle) + side * np.cos(axis_angle),
                   (0.32 + 0.14 * np.sin(axis_angle)) * arch - 0.43 * arch ** 4), axis=-1)

seed_index = np.arange(175)
seed_angle = seed_index * math.pi * (3 - math.sqrt(5))
seed_radius = 0.36 * np.sqrt((seed_index + 0.5) / len(seed_index))
seeds = np.column_stack((seed_radius * np.cos(seed_angle), seed_radius * np.sin(seed_angle),
                         0.23 - 0.75 * seed_radius ** 2))


def ease(value):
    x = np.clip(value, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def rotate(points, yaw, tilt, roll):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cx, sx = math.cos(tilt), math.sin(tilt)
    cz, sz = math.cos(roll), math.sin(roll)
    around_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    around_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    around_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return points @ (around_z @ around_x @ around_y).T


def project(points):
    return points[..., :2] * (7.2 / (7.2 - points[..., 2:3]))


def render(output):
    fig = plt.figure(figsize=(7.2, 12.8), dpi=150, facecolor="#080718")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-3, 3)
    ax.set_ylim(-16/3, 16/3)
    ax.set_aspect("equal")
    ax.axis("off")

    # Soft pools of light and a fixed star field provide depth cues.
    xx, yy = np.meshgrid(np.linspace(-3, 3, 420), np.linspace(-16/3, 16/3, 740))
    blue = np.exp(-((xx + 1.15)**2 / 2.3 + (yy - 0.65)**2 / 5.0))
    pink = np.exp(-((xx - 1.3)**2 / 2.6 + (yy + 0.8)**2 / 4.2))
    background = (np.array([0.025, 0.022, 0.072]) +
                  blue[..., None] * [0.026, 0.075, 0.17] +
                  pink[..., None] * [0.15, 0.024, 0.10])
    ax.imshow(background, extent=[-3, 3, -16/3, 16/3], origin="lower", zorder=0)
    rng = np.random.default_rng(34)
    stars = rng.uniform([-3, -5.33], [3, 5.33], size=(320, 2))
    ax.scatter(*stars.T, s=rng.uniform(0.2, 4, len(stars)), c="#b7b5fa", alpha=0.24, zorder=1)
    fig.text(0.5, 0.855, "METAMORPHOSIS", ha="center", color="#faf1ff",
             fontsize=27, fontweight="bold")
    labels = [
        fig.text(x, 0.157, name, ha="center", color="#dddcff", fontsize=12,
                 fontweight="semibold")
        for x, name in zip((0.24, 0.50, 0.76), ("CUBE", "SPIRAL", "FLOWER"))
    ]
    ax.plot([-2.04, 2.04], [-3.88, -3.88], color="#383050", lw=1.3, zorder=2)
    bar, = ax.plot([], [], color="#e0a4ff", lw=2, solid_capstyle="round", zorder=3)

    faces = PolyCollection([], edgecolors="none", zorder=2)
    ax.add_collection(faces)
    petals = PolyCollection([], edgecolors="none", zorder=3)
    ax.add_collection(petals)
    layers = [LineCollection([], linewidths=width, capstyle="round", zorder=4+i)
              for i, width in enumerate((15, 7, 2.5, 0.7))]
    for layer in layers:
        ax.add_collection(layer)
    pollen = ax.scatter([], [], s=9, linewidths=0, zorder=9)

    edge_fraction = (progress[:, 1:] + progress[:, :-1]) / 2
    petal_colors = PALETTE(np.linspace(0.22, 1.0, len(EDGES)))
    face_colors = PALETTE(np.linspace(0.03, 0.85, len(FACES)))
    seed_colors = plt.get_cmap("Wistia")(np.linspace(0.2, 0.94, len(seeds)))

    with FFMpegWriter(
        fps=FPS, codec="libx264",
        extra_args=["-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    ).saving(fig, str(output), dpi=150) as writer:
        for frame in range(FPS * DURATION):
            t = frame / FPS
            unwind = ease((t - 2.6) / 2.9)
            bloom = ease((t - 7.0) / 3.5)
            orient = ease((t - 3.0) / 4.0)
            yaw = (0.59 + 0.78 * t) * (1 - orient) + (0.24 * math.cos(t)) * orient
            tilt = -0.36 * (1 - bloom) + 0.17 * math.sin(t - 8) * bloom
            roll = 0.13 * t + 0.14 * math.sin(t)
            shape = ((cube * (1 - unwind) + spiral * unwind) * (1 - bloom)
                     + flower * bloom)
            shape *= 1 + 0.027 * bloom * math.sin(2 * t)
            turned = rotate(shape, yaw, tilt, roll)
            xy = project(turned)
            segments = np.stack((xy[:, :-1], xy[:, 1:]), axis=2).reshape(-1, 2, 2)
            depth = ((turned[:, :-1, 2] + turned[:, 1:, 2]) / 2).ravel()
            order = np.argsort(depth)
            wave = 0.04 * math.sin(t * 1.7)
            hue = np.clip(edge_fraction + wave, 0, 1)
            rgba = (PALETTE(hue) * (1 - bloom) +
                    np.broadcast_to(petal_colors[:, None, :], (*hue.shape, 4)) * bloom)
            for layer, opacity, white in zip(layers, (0.045, 0.12, 0.89, 0.52), (0, 0, 0.05, 0.82)):
                colors = rgba.reshape(-1, 4)[order].copy()
                colors[:, :3] = colors[:, :3] * (1 - white) + white
                colors[:, 3] = opacity * np.clip(0.77 + 0.17 * depth[order], 0.4, 1)
                layer.set_segments(segments[order])
                layer.set_colors(colors)

            panels = rotate(CORNERS, yaw, tilt, roll)[FACES]
            panel_order = np.argsort(panels[..., 2].mean(axis=1))
            glass = face_colors[panel_order].copy()
            glass[:, 3] = 0.29 * (1 - unwind) ** 2
            faces.set_verts(project(panels[panel_order]))
            faces.set_facecolors(glass)
            petal_order = np.argsort(turned[..., 2].mean(axis=1))
            fills = petal_colors[petal_order].copy()
            fills[:, 3] = 0.40 * ease((bloom - 0.48) / 0.52)
            petals.set_verts(xy[petal_order])
            petals.set_facecolors(fills)

            center = ease((bloom - 0.61) / 0.39)
            pollen.set_offsets(project(rotate(seeds, yaw, tilt, roll)))
            seed_colors[:, 3] = center
            pollen.set_facecolors(seed_colors)
            bar.set_data([-2.04, -2.04 + 4.08 * frame / (FPS * DURATION - 1)], [-3.88, -3.88])
            for label, weight in zip(labels, (1 - unwind, unwind * (1 - bloom), bloom)):
                label.set_alpha(0.39 + 0.61 * weight)
            writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    render(Path(__file__).with_suffix(".mp4"))
