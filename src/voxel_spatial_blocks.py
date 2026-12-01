"""Coordinate-only 2 x 2 x 2 subdivision of each label's world-space bounds."""
import numpy as np


BLOCK_COLORS = ("#0072b2", "#e69f00", "#009e73", "#cc79a7",
                "#d55e00", "#56b4e9", "#9b8700", "#6f4c9b")


def partition_blocks(coordinates_mm):
    """Split at the midpoint of voxel-center extrema; midpoint goes high.

    IDs 1..8 = 1 + x_high + 2*y_high + 4*z_high, using world mm (RAS),
    never storage indices. A zero-extent axis is assigned to its low half.
    Empty blocks are retained in summaries. Block sizes/counts may differ.
    """
    xyz = np.asarray(coordinates_mm, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Expected nonempty finite N x 3 world coordinates")
    lower, upper = xyz.min(axis=0), xyz.max(axis=0)
    middle = (lower+upper)/2
    halves = (xyz >= middle) & (upper > lower)
    ids = 1 + halves @ np.array([1, 2, 4])
    return ids.astype(int), dict(min_mm=lower.tolist(), midpoint_mm=middle.tolist(), max_mm=upper.tolist())


def block_caption(block_id):
    bits = [(block_id-1) >> axis & 1 for axis in range(3)]
    return "、".join(f"{axis}{'高' if bit else '低'}" for axis, bit in zip("xyz", bits))


def block_summaries(label, ids, score, q):
    rows = []
    for block in range(1, 9):
        selected = ids == block
        tested = selected & np.isfinite(score)
        significant = tested & (q < .05)
        rows.append(dict(label_id=label, block_id=block, block_position=block_caption(block),
                         color=BLOCK_COLORS[block-1], atlas_voxels=int(selected.sum()),
                         tested_voxels=int(tested.sum()), untestable_voxels=int((selected & ~tested).sum()),
                         significant_voxels=int(significant.sum()),
                         significant_fraction=float(significant.sum()/tested.sum()) if tested.any() else None,
                         median_score=float(np.median(score[tested])) if tested.any() else None,
                         max_score=float(score[tested].max()) if tested.any() else None))
    return rows


def draw_spatial_static(ax, xyz, ids, bounds, scores, q):
    """Companion 3D view with physical aspect ratios and shared block colors."""
    for block, color in enumerate(BLOCK_COLORS, 1):
        selected = ids == block
        nonsig = selected & np.isfinite(scores) & (q >= .05)
        sig = selected & np.isfinite(scores) & (q < .05)
        missing = selected & ~np.isfinite(scores)
        for mask, alpha, edge in ((nonsig, .25, "none"), (sig, .85, "#263238")):
            ax.scatter(*xyz[mask].T, color=color, s=12, alpha=alpha, edgecolors=edge, linewidths=.25)
        ax.scatter(*xyz[missing].T, color=color, s=18, marker="x", linewidths=.7)
    lo, mid, hi = (np.array(bounds[k]) for k in ("min_mm", "midpoint_mm", "max_mm"))
    # Intersections of split planes with bounding-box faces; no anatomy inference.
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        vertices = []
        for a, b in ((0, 0), (1, 0), (1, 1), (0, 1), (0, 0)):
            p = mid.copy()
            p[others[0]] = (lo if a == 0 else hi)[others[0]]
            p[others[1]] = (lo if b == 0 else hi)[others[1]]
            vertices.append(p)
        ax.plot(*np.array(vertices).T, color="#7b8790", linewidth=.6, alpha=.7)
    ax.set(xlabel="x（mm）", ylabel="y（mm）", zlabel="z（mm）", title="相同配色的 3D 空間位置")
    ax.set_box_aspect(np.maximum(hi-lo, 1))
    ax.view_init(elev=24, azim=-62)
