# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Draw the figures of ``docs/mdp.md``.

The scene figures put frames, distances and labels on the images of ``scripts/render_mdp_figures.py``: every
position comes from the JSON written next to the images (projected by the renderer), so the figures stay correct
when a task changes and only label offsets are chosen here. The reward figures are plotted from the task
configurations' numbers, which are repeated below with their source.

.. code-block:: bash

    uv run --extra isaacsim python tools/docs/annotate_mdp_figures.py [--raw logs/mdp_figures] [--out docs/figures/mdp]
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from PIL import Image  # noqa: E402

plt.rcParams.update(
    {
        "mathtext.fontset": "stix",
        "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
        "axes.unicode_minus": False,
    }
)

DPI = 150
FIGURE_WIDTH = 12.0  # [in]
AXIS_COLORS = {"x": "#ff3b30", "y": "#34c759", "z": "#2f7bff"}
ERROR_COLOR = "#ffd21f"  # tracking errors
COMMAND_COLOR = "#35d6ff"  # what the policy observes or is commanded
MEASURED_COLOR = "#ff9d00"
REFERENCE_COLOR = "#f2f2f2"
SUPPORT_COLOR = "#34c759"
PANEL_COLOR = "#2b2f36"  # background of drawn (not rendered) panels, close to the rendered floor
DARK_STROKE = [patheffects.withStroke(linewidth=3.5, foreground="black")]
LINE_STROKE = [patheffects.Stroke(linewidth=6, foreground="black"), patheffects.Normal()]
LABEL_SIZE = 21
JOINT_LABEL_SIZE = 15  # [pt]; a smaller FIGURE_WIDTH (e.g. for slides) needs a larger JOINT_LABEL_GAP
JOINT_LABEL_GAP = 50  # smallest vertical distance between joint names [px of the rendered image]


# ---------------------------------------------------------------------------------------------------- helpers
def load(raw: str, scene: str) -> tuple[dict, dict]:
    """Record of a scene and its view images."""
    with open(os.path.join(raw, f"{scene}.json")) as file:
        record = json.load(file)
    images = {
        view: np.asarray(Image.open(os.path.join(raw, data["image"])).convert("RGB"))
        for view, data in record["views"].items()
    }
    return record, images


def flat(points) -> np.ndarray:
    """Image points of a nested list of points and point lists as one array. Shape (N, 2)."""
    out = []

    def visit(node) -> None:
        if len(node) == 2 and all(np.isscalar(value) for value in node):
            out.append(node)
        else:
            for child in node:
                visit(child)

    visit(points)
    return np.asarray(out, dtype=float)


def fit_box(points, size, pad=(80, 80, 80, 80), aspect: float | None = None) -> tuple[float, float, float, float]:
    """Box around image points grown by ``pad`` (left, top, right, bottom) [px], widened or heightened to
    ``aspect`` (width / height) about its centre and shifted to stay inside the image."""
    pts = flat(points)
    left, top = pts.min(0) - pad[:2]
    right, bottom = pts.max(0) + pad[2:]
    if aspect is not None:
        width, height = right - left, bottom - top
        if width / height < aspect:
            grow = aspect * height - width
            left, right = left - grow / 2, right + grow / 2
        else:
            grow = width / aspect - height
            top, bottom = top - grow / 2, bottom + grow / 2
    for lo, hi, limit in ((left, right, size[0]), (top, bottom, size[1])):
        if hi - lo > limit:
            raise ValueError(f"the box ({hi - lo:.0f} px) does not fit the image ({limit} px)")
    shift_x = max(0.0, -left) - max(0.0, right - size[0])
    shift_y = max(0.0, -top) - max(0.0, bottom - size[1])
    return (left + shift_x, top + shift_y, right + shift_x, bottom + shift_y)


def figure(aspects: list[float], gap: float = 0.012):
    """Figure of panels side by side with equal height; ``aspects`` are their width / height ratios."""
    usable = 1.0 - gap * (len(aspects) - 1)
    height = FIGURE_WIDTH * usable / sum(aspects)
    fig = plt.figure(figsize=(FIGURE_WIDTH, height), dpi=DPI)
    axes, left = [], 0.0
    for aspect in aspects:
        width = usable * aspect / sum(aspects)
        axes.append(fig.add_axes((left, 0.0, width, 1.0)))
        left += width + gap
    return fig, axes


def show(ax, image: np.ndarray, box) -> None:
    """Show the part ``box`` of an image; the axes keep the pixel coordinates of the whole image."""
    ax.imshow(image, extent=(0, image.shape[1], image.shape[0], 0), interpolation="lanczos")
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[3], box[1])
    ax.axis("off")


def aspect_of(box) -> float:
    return (box[2] - box[0]) / (box[3] - box[1])


def label(ax, xy, text: str, offset=(10, 10), size=LABEL_SIZE, color="white", ha="left", va="center", **kwargs):
    """Text next to an image point; ``offset`` is in points (x right, y up)."""
    return ax.annotate(
        text, xy=xy, xytext=offset, textcoords="offset points", fontsize=size, color=color, ha=ha, va=va,
        path_effects=DARK_STROKE, annotation_clip=False, **kwargs,
    )  # fmt: skip


def tag(ax, text: str) -> None:
    """Panel title in the top left corner."""
    ax.text(
        0.012, 0.985, text, transform=ax.transAxes, fontsize=15, color="white", ha="left", va="top",
        bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none", "boxstyle": "round,pad=0.35"},
    )  # fmt: skip


def arrow(ax, start, end, color: str, width: float = 4.0, style: str = "-|>", ls: str = "-", alpha: float = 1.0):
    ax.annotate(
        "", xy=end, xytext=start, annotation_clip=False,
        arrowprops={
            "arrowstyle": style, "color": color, "lw": width, "ls": ls, "alpha": alpha, "mutation_scale": 20,
            "shrinkA": 0, "shrinkB": 0,
            "path_effects": [patheffects.Stroke(linewidth=width + 2.5, foreground="black", alpha=alpha),
                             patheffects.Normal()],
        },
    )  # fmt: skip


def frame(ax, points, name: str | None = None, offset=(10, -14), width: float = 4.0, alpha: float = 1.0, **kwargs):
    """Axes of a frame (origin, x, y, z tips) as red, green and blue arrows and its name next to the origin."""
    origin = points[0]
    for axis, tip in zip("xyz", points[1:], strict=True):
        arrow(ax, origin, tip, AXIS_COLORS[axis], width=width, alpha=alpha)
    if name:
        label(ax, origin, name, offset=offset, **kwargs)


def line(ax, points, color: str, width: float = 3.0, ls="-", alpha: float = 1.0, stroke: bool = True, **kwargs):
    pts = np.asarray(points)
    ax.plot(
        pts[:, 0], pts[:, 1], color=color, lw=width, ls=ls, alpha=alpha, solid_capstyle="round",
        path_effects=[patheffects.Stroke(linewidth=width + 2.2, foreground="black", alpha=alpha),
                      patheffects.Normal()] if stroke else None, **kwargs,
    )  # fmt: skip


def dots(ax, points, color: str, size: float = 90, edge: float = 1.2, **kwargs):
    pts = np.asarray(points).reshape(-1, 2)
    ax.scatter(pts[:, 0], pts[:, 1], s=size, color=color, edgecolor="black", linewidth=edge, zorder=6, **kwargs)


def middle(a, b) -> np.ndarray:
    return 0.5 * (np.asarray(a) + np.asarray(b))


def spread(values: list[float], gap: float) -> list[float]:
    """Values moved apart to at least ``gap`` while staying centred on the originals (label de-overlap)."""
    order = np.argsort(values)
    wanted = np.asarray(values, dtype=float)[order]
    placed = wanted.copy()
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + gap)
    placed -= (placed - wanted).mean()
    out = np.empty_like(placed)
    out[order] = placed
    return out.tolist()


def save(fig, out: str, name: str) -> None:
    path = os.path.join(out, name)
    fig.savefig(path, dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------------------------------------------- scenes
def joints_figure(raw: str, out: str) -> None:
    """Joint names of RB-Y1 Model A: every joint axis as a red bar, its name beside the robot."""
    record, images = load(raw, "joints")
    view = record["views"]["front"]
    joints = view["joints"]
    origins = np.asarray([j[1] for j in joints.values()])
    box = fit_box(origins, view["size"], pad=(470, 130, 470, 150))
    fig, (ax,) = figure([aspect_of(box)])
    show(ax, images["front"], box)
    for points in joints.values():
        ax.plot(
            *zip(points[0], points[2], strict=True), color="#ff3b30", lw=7, solid_capstyle="butt",
            path_effects=[patheffects.Stroke(linewidth=9.5, foreground="white"), patheffects.Normal()],
        )  # fmt: skip
    # front view: the robot's right side and torso are labelled on the left, its left side and head on the right
    sides = (
        ([n for n in joints if n.startswith(("right_", "torso_"))], origins[:, 0].min() - 150, "right"),
        ([n for n in joints if n.startswith(("left_", "head_"))], origins[:, 0].max() + 150, "left"),
    )
    for names, x_label, ha in sides:
        ys = spread([joints[n][1][1] for n in names], gap=JOINT_LABEL_GAP)
        for name, y in zip(names, ys, strict=True):
            origin = joints[name][1]
            ax.plot([origin[0], x_label], [origin[1], y], color="white", lw=1.1, alpha=0.9)
            label(ax, (x_label, y), name, offset=(-6 if ha == "right" else 6, 0), size=JOINT_LABEL_SIZE, ha=ha)
    save(fig, out, "rby1_joints.png")


def target_box_edges(corners) -> list[tuple]:
    """The 12 edges of a box whose 8 corners are ordered by (x, y, z) bits."""
    return [(corners[i], corners[j]) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]


def reach_figure(raw: str, out: str) -> None:
    """Reach: where targets come from (left) and the errors between the hand and the target (right)."""
    record, images = load(raw, "reach")
    wide, close = record["views"]["wide"], record["views"]["close"]
    box_wide = fit_box([wide["frames"]["base"], wide["target_box"]], wide["size"], pad=(430, 520, 430, 150))
    box_close = fit_box(
        [close["frames"]["ee"], close["frames"]["goal"]], close["size"], pad=(330, 250, 330, 250),
        aspect=1.25,
    )  # fmt: skip
    fig, (ax_wide, ax_close) = figure([aspect_of(box_wide), aspect_of(box_close)])

    show(ax_wide, images["wide"], box_wide)
    tag(ax_wide, "(a) 목표는 {Base} 기준 상자 안에서 뽑는다")
    for start, end in target_box_edges(wide["target_box"]):
        line(ax_wide, [start, end], COMMAND_COLOR, width=1.8, stroke=False)
    corner = max(wide["target_box"], key=lambda p: p[0])
    label(ax_wide, corner, "목표 위치 범위", offset=(14, 6), size=15, color=COMMAND_COLOR)
    arrow(ax_wide, wide["frames"]["base"][0], wide["frames"]["goal"][0], COMMAND_COLOR, width=2.2, ls=(0, (5, 3)))
    label(ax_wide, middle(wide["frames"]["base"][0], wide["frames"]["goal"][0]), r"$p_{goal}^{base}$",
          offset=(-12, 0), ha="right", color=COMMAND_COLOR)  # fmt: skip
    frame(ax_wide, wide["frames"]["base"], r"$\{Base\}$", offset=(16, -16))
    frame(ax_wide, wide["frames"]["goal"], width=2.5)
    label(ax_wide, wide["frames"]["goal"][0], r"$\{Goal\}$", offset=(-14, -14), ha="right")

    show(ax_close, images["close"], box_close)
    tag(ax_close, "(b) 손목 {EE}와 목표 {Goal} 사이의 오차")
    ee, goal, ghost = close["frames"]["ee"], close["frames"]["goal"], close["frames"]["ee_at_goal"]
    line(ax_close, [ee[0], goal[0]], ERROR_COLOR, width=3.5)
    label(ax_close, middle(ee[0], goal[0]), r"$e_p$", offset=(12, 10), color=ERROR_COLOR, size=24)
    # the hand's axes copied to the target (dashed): the rotation between them and the target's axes is e_theta
    for axis, tip in zip("xyz", ghost[1:], strict=True):
        line(ax_close, [ghost[0], tip], AXIS_COLORS[axis], width=2.8, ls=(0, (2.5, 1.8)), stroke=False)
    # the end effector is the wrist frame; the tool mount below it shows where a gripper would start
    line(ax_close, [ee[0], close["flange"][0]], "white", width=2.0, ls=(0, (3, 2)))
    dots(ax_close, close["flange"], "white", size=70)
    label(ax_close, close["flange"][0], "ee_right (장착면)", offset=(12, -4), size=14)
    frame(ax_close, ee, r"$\{EE\}$", offset=(22, -26))
    label(ax_close, ee[0], "손목 link_right_arm_6", offset=(22, -52), size=14)
    frame(ax_close, goal, r"$\{Goal\}$", offset=(-14, -18), ha="right")
    # arc from the copied z axis to the target's z axis
    arc = [goal[0] + 0.72 * (np.asarray(p) - goal[0]) for p in (ghost[3], goal[3])]
    bulge = middle(*arc) + 0.28 * (middle(*arc) - np.asarray(goal[0]))
    curve = [(1 - t) ** 2 * arc[0] + 2 * t * (1 - t) * bulge + t**2 * arc[1] for t in np.linspace(0, 1, 20)]
    line(ax_close, curve, ERROR_COLOR, width=2.5)
    label(ax_close, bulge, r"$e_\theta$", offset=(4, 14), color=ERROR_COLOR, size=24)
    save(fig, out, "reach.png")


def deploy_reach_figure(raw: str, out: str) -> None:
    """Deploy Reach: targets come from a bank of reachable poses and are observed in the ``link_torso_5`` frame."""
    record, images = load(raw, "deploy_reach")
    view = record["views"]["wide"]
    frames = view["frames"]
    inside = [p for p in view["bank"] if 0 <= p[0] < view["size"][0] and 0 <= p[1] < view["size"][1]]
    box = fit_box(
        [frames["torso_5"], frames["ee"], frames["wrist"], frames["goal"], inside],
        view["size"],
        pad=(60, 60, 60, 60),
        aspect=1.75,
    )
    fig, (ax,) = figure([aspect_of(box)])
    show(ax, images["wide"], box)
    dots(ax, inside, COMMAND_COLOR, size=10, edge=0.0, alpha=0.55)
    anchor = min(inside, key=lambda p: p[0] - 0.6 * p[1])
    label(ax, anchor, "자세 뱅크: 도달 가능한 목표 위치", offset=(0, 16), size=15, color=COMMAND_COLOR, ha="left")
    arrow(ax, frames["torso_5"][0], frames["goal"][0], COMMAND_COLOR, width=2.6, ls=(0, (5, 3)))
    label(ax, middle(frames["torso_5"][0], frames["goal"][0]), r"$p_{goal}^{torso_5}$", offset=(0, 18),
          color=COMMAND_COLOR, ha="center")  # fmt: skip
    line(ax, [frames["ee"][0], frames["goal"][0]], ERROR_COLOR, width=3.5)
    label(ax, middle(frames["ee"][0], frames["goal"][0]), r"$e_p$", offset=(-4, -20), color=ERROR_COLOR, size=24,
          ha="center")  # fmt: skip
    frame(ax, frames["torso_5"], r"$\{torso_5\}$", offset=(16, 20))
    # the end effector is the gripper's tool centre point, 26 cm beyond the wrist link along the tool axis
    line(ax, [frames["wrist"][0], frames["ee"][0]], "white", width=2.0, ls=(0, (3, 2)))
    dots(ax, frames["wrist"][0], "white", size=60)
    label(ax, frames["wrist"][0], "손목 link_right_arm_6 (EE에서 26 cm)", offset=(14, 14), size=14)
    frame(ax, frames["ee"], r"$\{EE\}$ 핑거 끝 중점", offset=(18, -20))
    frame(ax, frames["goal"], r"$\{Goal\}$", offset=(-16, -16), ha="right")
    save(fig, out, "deploy_reach.png")


def gear_figure(raw: str, out: str) -> None:
    """Gear assembly: the scene (left) and the keypoints whose distance is the reward (right)."""
    record, images = load(raw, "gear")
    wide, close = record["views"]["wide"], record["views"]["close"]
    keypoints = {name: np.asarray(points) for name, points in close["keypoints"].items()}
    box_close = fit_box(list(keypoints.values()), close["size"], pad=(110, 150, 110, 90), aspect=1.25)
    box_wide = fit_box(
        [wide["frames"]["wrist"], wide["frames"]["gear_base"]], wide["size"], pad=(420, 420, 420, 470),
        aspect=0.8,
    )  # fmt: skip
    fig, (ax_wide, ax_close) = figure([aspect_of(box_wide), aspect_of(box_close)])

    show(ax_wide, images["wide"], box_wide)
    tag(ax_wide, "(a) 그리퍼로 쥔 기어를 받침의 축에 끼운다")
    hub, shaft, base = wide["hub"][0], wide["frames"]["shaft"][0], wide["frames"]["gear_base"][0]
    label(
        ax_wide, hub, "쥔 기어", offset=(46, 34), size=16, arrowprops={"arrowstyle": "-", "color": "white", "lw": 1.2}
    )
    label(ax_wide, shaft, r"축 $p_{shaft}$", offset=(52, -22), size=16, color=COMMAND_COLOR,
          arrowprops={"arrowstyle": "-", "color": COMMAND_COLOR, "lw": 1.2})  # fmt: skip
    label(ax_wide, base, "받침", offset=(-50, -36), size=16, ha="right",
          arrowprops={"arrowstyle": "-", "color": "white", "lw": 1.2})  # fmt: skip
    label(ax_wide, wide["frames"]["wrist"][0], "link_right_arm_6", offset=(40, 30), size=14,
          arrowprops={"arrowstyle": "-", "color": "white", "lw": 1.2})  # fmt: skip

    show(ax_close, images["close"], box_close)
    tag(ax_close, "(b) 기어와 받침에 7개씩 둔 키포인트")
    colors = {"gear": MEASURED_COLOR, "gear_base": COMMAND_COLOR}
    for name, points in keypoints.items():
        for tip in points[1:]:
            line(ax_close, [points[0], tip], colors[name], width=1.6, stroke=False, alpha=0.9)
    for a, b in zip(keypoints["gear"], keypoints["gear_base"], strict=True):
        line(ax_close, [a, b], ERROR_COLOR, width=2.4, ls=(0, (3, 2)), stroke=False)
    for name, points in keypoints.items():
        dots(ax_close, points, colors[name], size=85)
    frame(ax_close, close["frames"]["gear"], r"$\{Gear\}$", offset=(-14, 18), ha="right", width=3.2)
    frame(ax_close, close["frames"]["gear_base"], r"$\{Base_{gear}\}$", offset=(16, -22), width=3.2)
    # label one keypoint pair: the one along +x of each frame
    label(ax_close, keypoints["gear"][1], r"$k_i^{gear}$", offset=(12, 14), color=MEASURED_COLOR)
    label(ax_close, keypoints["gear_base"][1], r"$k_i^{base}$", offset=(12, -16), color=COMMAND_COLOR)
    ax_close.text(
        0.985, 0.03, r"$d_{kp}=\frac{1}{7}\sum_{i=1}^{7}\Vert k_i^{gear}-k_i^{base}\Vert$",
        transform=ax_close.transAxes, fontsize=19, color="white", ha="right", va="bottom",
        bbox={"facecolor": "black", "alpha": 0.6, "edgecolor": "none", "boxstyle": "round,pad=0.4"},
    )  # fmt: skip
    save(fig, out, "gear.png")


def inset_polygon(polygon: np.ndarray, margin: float) -> np.ndarray:
    """Convex counterclockwise polygon moved inward by ``margin`` on every edge."""
    edges = np.roll(polygon, -1, axis=0) - polygon
    normals = np.stack((-edges[:, 1], edges[:, 0]), axis=1) / np.linalg.norm(edges, axis=1, keepdims=True)
    starts = polygon + margin * normals
    out = []
    for i in range(len(polygon)):
        j = (i - 1) % len(polygon)
        # intersection of the moved edges j and i
        t = np.linalg.solve(np.stack((edges[j], -edges[i]), axis=1), starts[i] - starts[j])[0]
        out.append(starts[j] + t * edges[j])
    return np.asarray(out)


def dance_figure(raw: str, out: str) -> None:
    """Dance: tracking errors on the rendered robot (left) and the base and balance terms seen from above (right)."""
    record, images = load(raw, "dance")
    view, values = record["views"]["wide"], record["values"]
    measured, reference = np.asarray(view["keypoints"]), np.asarray(view["keypoints_ref"])
    floor = [view["frames"]["base"], view["frames"]["base_ref"], view["support_polygon"]]
    box = fit_box([measured, reference, *floor], view["size"], pad=(200, 150, 200, 110), aspect=0.82)
    fig, (ax, top) = figure([aspect_of(box), 0.95])

    show(ax, images["wide"], box)
    tag(ax, "(a) 기준 동작(흰색 점선)과 실제 자세(주황)")
    bodies = values["keypoint_bodies"]
    index = {name.removeprefix("link_"): i for i, name in enumerate(bodies)}
    chains = (("torso_5", "right_arm_3", "right_arm_6"), ("torso_5", "left_arm_3", "left_arm_6"), ("torso_5", "head_1"))
    for chain in chains:
        ids = [index[name] for name in chain]
        line(ax, reference[ids], REFERENCE_COLOR, width=2.6, ls=(0, (4, 3)), stroke=False)
        line(ax, measured[ids], MEASURED_COLOR, width=3.2)
    for a, b in zip(measured, reference, strict=True):
        line(ax, [a, b], ERROR_COLOR, width=1.8, stroke=False)
    dots(ax, reference, REFERENCE_COLOR, size=60)
    dots(ax, measured, MEASURED_COLOR, size=80)
    hand = index["right_arm_6"]
    label(ax, measured[hand], r"$p_k$", offset=(4, 20), color=MEASURED_COLOR, ha="center")
    label(ax, reference[hand], r"$p_k^{ref}$", offset=(-12, 16), ha="right")
    polygon = np.asarray(view["support_polygon"])
    ax.fill(polygon[:, 0], polygon[:, 1], color=SUPPORT_COLOR, alpha=0.3)
    line(ax, np.vstack((polygon, polygon[:1])), SUPPORT_COLOR, width=2.2, stroke=False)
    frame(ax, view["frames"]["base_ref"], r"$\{Base_{ref}\}$", offset=(-14, -22), ha="right", width=3.0, alpha=0.75)
    frame(ax, view["frames"]["base"], r"$\{Base\}$", offset=(18, -22), width=3.6)

    # top view in the measured base frame: x forward (up), y to the left
    def plot(points) -> np.ndarray:
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        return np.stack((-pts[:, 1], pts[:, 0]), axis=1)

    top.set_facecolor(PANEL_COLOR)
    tag(top, "(b) 위에서 본 베이스: 위치 오차와 균형")
    support = np.asarray(values["support_polygon_b"])
    inner = inset_polygon(support, ZMP_MARGIN)
    top.fill(*plot(support).T, color=SUPPORT_COLOR, alpha=0.22)
    top.plot(*plot(np.vstack((support, support[:1]))).T, color=SUPPORT_COLOR, lw=2.2)
    top.fill(*plot(inner).T, color=SUPPORT_COLOR, alpha=0.35)
    top.plot(*plot(np.vstack((inner, inner[:1]))).T, color=SUPPORT_COLOR, lw=1.2, ls=(0, (4, 3)))
    rear = inner[np.argmin(inner[:, 0])]
    top.text(*plot(0.35 * inner.mean(0) + 0.65 * rear)[0], r"$S_{ZMP}=1$", color="white", fontsize=15, ha="center",
             va="center")  # fmt: skip
    top.text(*plot(support[1])[0] + (0.012, 0.012), r"$\mathcal{S}$", color=SUPPORT_COLOR, fontsize=22, ha="right",
             va="bottom")  # fmt: skip
    # zero-moment point: trace of the windows, the newest marked, and its distance to the nearest edge
    zmp = np.asarray(values["zmp_windows_b"])
    top.plot(*plot(zmp).T, color=ERROR_COLOR, lw=1.4, alpha=0.8)
    top.scatter(*plot(zmp[-1]).T, s=170, marker="X", color=ERROR_COLOR, edgecolor="black", zorder=6)
    edges = np.roll(support, -1, axis=0) - support
    normals = np.stack((-edges[:, 1], edges[:, 0]), axis=1) / np.linalg.norm(edges, axis=1, keepdims=True)
    distances = ((zmp[-1] - support) * normals).sum(1)
    nearest = int(np.argmin(distances))
    foot = zmp[-1] - distances[nearest] * normals[nearest]
    top.plot(*plot(np.stack((zmp[-1], foot))).T, color=ERROR_COLOR, lw=2.0, ls=(0, (2, 2)))
    top.text(*plot(middle(zmp[-1], foot))[0] + (0.0, -0.035), r"$d$", color=ERROR_COLOR, fontsize=20, ha="center")
    top.text(*plot(zmp[-1])[0] + (-0.015, 0.02), "ZMP", color=ERROR_COLOR, fontsize=15, ha="right")

    def planar_frame(origin, yaw: float, name: str, alpha: float, offset) -> None:
        origin = np.asarray(origin)
        for axis, color in ((0.0, AXIS_COLORS["x"]), (np.pi / 2, AXIS_COLORS["y"])):
            tip = origin + 0.11 * np.array([np.cos(yaw + axis), np.sin(yaw + axis)])
            top.annotate("", xy=plot(tip)[0], xytext=plot(origin)[0],
                         arrowprops={"arrowstyle": "-|>", "color": color, "lw": 3.2, "alpha": alpha,
                                     "mutation_scale": 18, "shrinkA": 0, "shrinkB": 0})  # fmt: skip
        top.annotate(name, xy=plot(origin)[0], xytext=offset, textcoords="offset points", color="white",
                     fontsize=18, alpha=min(1.0, alpha + 0.2), ha="center")  # fmt: skip

    dx, dy, dyaw = values["base_error_b"]
    planar_frame((0.0, 0.0), 0.0, r"$\{Base\}$", 1.0, (34, -24))
    planar_frame((dx, dy), dyaw, r"$\{Base_{ref}\}$", 0.7, (-8, -30))
    # the reference seen from the measured base: forward, sideways and heading differences
    top.plot(*plot([(0, 0), (dx, 0), (dx, dy)]).T, color=COMMAND_COLOR, lw=1.8, ls=(0, (4, 3)))
    top.text(*plot((0.78 * dx, 0))[0] + (0.012, 0.0), r"$\Delta x$", color=COMMAND_COLOR, fontsize=18, ha="left",
             va="center")  # fmt: skip
    top.text(*plot((dx, dy / 2))[0] + (0.0, 0.014), r"$\Delta y$", color=COMMAND_COLOR, fontsize=18, ha="center")
    heading = np.linspace(0.0, dyaw, 20)
    arc = np.stack((dx + 0.07 * np.cos(heading), dy + 0.07 * np.sin(heading)), axis=1)
    top.plot(*plot(arc).T, color=COMMAND_COLOR, lw=1.8)
    top.plot(*plot([(dx, dy), (dx + 0.1, dy)]).T, color=COMMAND_COLOR, lw=1.0, ls=":")
    top.text(*plot(arc[len(arc) // 2])[0] + (0.0, 0.016), r"$\Delta\psi$", color=COMMAND_COLOR, fontsize=18,
             ha="center")  # fmt: skip
    # view limits: everything drawn plus a margin, at the panel's aspect ratio
    reach = [(dx + 0.2, dy - 0.1), (dx + 0.2, dy + 0.1), (dx - 0.1, dy - 0.1), (dx - 0.1, dy + 0.1), (0.13, 0.0)]
    drawn = plot(np.vstack((support, zmp, reach)))
    bounds = top.get_position()
    ratio = (bounds.height * fig.get_figheight()) / (bounds.width * fig.get_figwidth())
    centre, extent = (drawn.max(0) + drawn.min(0)) / 2, drawn.max(0) - drawn.min(0)
    half = max(extent[0], extent[1] / ratio) / 2 + 0.05
    top.set_xlim(centre[0] - half, centre[0] + half)
    top.set_ylim(centre[1] - half * ratio, centre[1] + half * ratio)
    top.set_aspect("equal", adjustable="box")
    top.set_xticks([])
    top.set_yticks([])
    for spine in top.spines.values():
        spine.set_visible(False)
    # scale bar
    x0, y0 = centre[0] - half + 0.03, centre[1] - half * ratio + 0.03
    top.plot([x0, x0 + 0.1], [y0, y0], color="white", lw=3)
    top.text(x0 + 0.05, y0 + 0.012, "10 cm", color="white", fontsize=13, ha="center")
    save(fig, out, "dance.png")


# ---------------------------------------------------------------------------------------------------- rewards
ZMP_MARGIN = 0.05  # dance_env_cfg.py: tipping_margin margin [m]
ZMP_MAX_SHORTFALL = 0.10  # dance_env_cfg.py: TIPPING_MAX_SHORTFALL [m]
DEPLOY_POSITION_TERMS = ((-1.0, None), (0.6, 0.1), (0.6, 0.02))  # deploy_env_cfg.py: weight, tanh std [m]
DEPLOY_ORIENTATION_TERMS = ((-0.5, None), (0.4, 0.2), (0.3, 0.05))  # weight, tanh std [rad]
GEAR_DISTANCE_WEIGHT, GEAR_KERNEL_WEIGHT = -1.5, 1.5  # gear_assembly_env_cfg.py
GEAR_KERNELS = ((50.0, 1e-4), (300.0, 1e-4))  # kp_exp_coeffs (a, b)
PLOT_COLORS = ("#8a8f98", "#2f7bff", "#ff9d00", "#111111")


def reward_axes(count: int, height: float = 3.4):
    fig, axes = plt.subplots(1, count, figsize=(FIGURE_WIDTH, height), dpi=DPI)
    for ax in np.atleast_1d(axes):
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0.0, color="#666666", lw=0.8)
    return fig, np.atleast_1d(axes)


def deploy_reach_reward_figure(out: str) -> None:
    """Deploy Reach tracking rewards against the error: the narrow kernels only act in the last centimetres."""
    fig, axes = reward_axes(2)
    cases = (
        (axes[0], DEPLOY_POSITION_TERMS, np.linspace(0.0, 0.3, 400), 100.0, "위치 오차 $e_p$ [cm]", "e_p"),
        (axes[1], DEPLOY_ORIENTATION_TERMS, np.linspace(0.0, np.radians(40.0), 400), np.degrees(1.0),
         r"자세 오차 $e_\theta$ [°]", r"e_\theta"),
    )  # fmt: skip
    for ax, terms, error, scale, xlabel, symbol in cases:
        total = np.zeros_like(error)
        for (weight, std), color in zip(terms, PLOT_COLORS, strict=False):
            value = weight * error if std is None else weight * (1.0 - np.tanh(error / std))
            total += value
            name = rf"${weight:.1f}\,{symbol}$" if std is None else rf"${weight:.1f}\,(1-\tanh({symbol}/{std:g}))$"
            ax.plot(error * scale, value, color=color, lw=1.8, label=name)
        ax.plot(error * scale, total, color=PLOT_COLORS[3], lw=2.8, label="합")
        ax.set_xlabel(xlabel)
        ax.set_xlim(0.0, error[-1] * scale)
        ax.legend(fontsize=9.5, frameon=False)
    axes[0].set_ylabel("보상")
    fig.tight_layout()
    save(fig, out, "deploy_reach_reward.png")


def gear_reward_figure(out: str) -> None:
    """Gear keypoint rewards against the keypoint distance."""
    fig, (ax,) = reward_axes(1, height=3.2)
    distance = np.linspace(0.0, 0.1, 500)
    linear = GEAR_DISTANCE_WEIGHT * distance
    ax.plot(distance * 1000, linear, color=PLOT_COLORS[0], lw=1.8, label=r"$-1.5\,d_{kp}$")
    total = linear.copy()
    for (a, b), color in zip(GEAR_KERNELS, PLOT_COLORS[1:], strict=False):
        kernel = GEAR_KERNEL_WEIGHT / (np.exp(a * distance) + b + np.exp(-a * distance))
        total += kernel
        ax.plot(distance * 1000, kernel, color=color, lw=1.8, label=rf"$1.5\,\kappa_{{{a:g}}}(d_{{kp}})$")
    ax.plot(distance * 1000, total, color=PLOT_COLORS[3], lw=2.8, label="합")
    ax.set_xlabel("키포인트 거리 $d_{kp}$ [mm]")
    ax.set_ylabel("보상")
    ax.set_xlim(0.0, 100.0)
    ax.legend(fontsize=10, frameon=False)
    fig.set_size_inches(FIGURE_WIDTH * 0.55, 3.2)
    fig.tight_layout()
    save(fig, out, "gear_reward.png")


def dance_balance_figure(out: str) -> None:
    """Balance score against the distance of the zero-moment point to the nearest support edge."""
    fig, (ax,) = reward_axes(1, height=3.2)
    distance = np.linspace(-0.08, 0.12, 500)
    score = 1.0 - np.clip(np.clip(ZMP_MARGIN - distance, 0.0, None) ** 2 / ZMP_MAX_SHORTFALL**2, None, 1.0)
    ax.plot(distance * 100, score, color=PLOT_COLORS[3], lw=2.8)
    ax.axvline(0.0, color=SUPPORT_COLOR, lw=1.6)
    ax.axvline(ZMP_MARGIN * 100, color=SUPPORT_COLOR, lw=1.2, ls="--")
    ax.text(0.2, 0.06, "지지 영역 경계", color="#1e8a3c", fontsize=10, rotation=90, va="bottom")
    ax.text(ZMP_MARGIN * 100 + 0.2, 0.06, "여유 5 cm", color="#1e8a3c", fontsize=10, rotation=90, va="bottom")
    ax.set_xlabel("ZMP에서 가장 가까운 경계까지 거리 $d$ [cm]  (안쪽이 +)")
    ax.set_ylabel("$S_{ZMP}$")
    ax.set_xlim(-8.0, 12.0)
    ax.set_ylim(-0.05, 1.08)
    fig.set_size_inches(FIGURE_WIDTH * 0.55, 3.2)
    fig.tight_layout()
    save(fig, out, "dance_balance.png")


SCENE_FIGURES = {
    "joints": joints_figure,
    "reach": reach_figure,
    "deploy_reach": deploy_reach_figure,
    "gear": gear_figure,
    "dance": dance_figure,
}
REWARD_FIGURES = (deploy_reach_reward_figure, gear_reward_figure, dance_balance_figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the figures of docs/mdp.md.")
    parser.add_argument("--raw", default="logs/mdp_figures", help="Directory written by render_mdp_figures.py.")
    parser.add_argument("--out", default="docs/figures/mdp", help="Directory of the figures.")
    parser.add_argument("--scene", choices=sorted(SCENE_FIGURES), nargs="*", default=None, help="Scenes to draw.")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for scene in args.scene if args.scene is not None else SCENE_FIGURES:
        if os.path.exists(os.path.join(args.raw, f"{scene}.json")):
            SCENE_FIGURES[scene](args.raw, args.out)
        else:
            print("skipped", scene, "(not rendered)")
    if args.scene is None:
        for draw in REWARD_FIGURES:
            draw(args.out)


if __name__ == "__main__":
    main()
