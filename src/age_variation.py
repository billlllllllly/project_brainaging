"""Age-group variability of each subject's raw voxel-bin counts."""

import argparse
from pathlib import Path


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cbook import boxplot_stats
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np


def group_summary(matrix, groups):
    result = {}
    for group, indices in sorted(groups.items()):
        values = matrix[indices].astype(float)
        result[group] = dict(n=len(indices), mean=values.mean(axis=0),
                             sd=values.std(axis=0, ddof=1) if len(indices) > 1 else np.full(values.shape[1], np.nan))
    return result


def configure(ax):
    ax.set_xlim(0, 2)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def render_age_variation(matrix, edges, groups, output_dir, dpi=160):
    if not groups:
        raise ValueError("No subjects with valid voxels and ages")
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = group_summary(matrix, groups)
    # Values outside [0,2] are still retained in the source counts and statistics.
    visible = (edges[:-1] >= 0) & (edges[1:] <= 2 + 1e-12)
    bins = np.flatnonzero(visible)
    if not bins.size:
        raise ValueError("No histogram bins within [0,2]")
    local_edges = edges[bins[0]:bins[-1] + 2]
    centers = (edges[bins] + edges[bins + 1]) / 2
    fig_sd, axes_sd = plt.subplots(len(groups), 1, figsize=(12, 3 * len(groups)), sharex=True, sharey=True, squeeze=False)
    fig_box, axes_box = plt.subplots(len(groups), 1, figsize=(12, 3 * len(groups)), sharex=True, sharey=True, squeeze=False)
    for index, (group, summary) in enumerate(summaries.items()):
        color = plt.get_cmap("tab10")(index)
        mean, sd = summary["mean"][bins], summary["sd"][bins]
        ax = axes_sd[index, 0]
        ax.stairs(mean, local_edges, baseline=None, color=color, linewidth=1.6, label="Mean")
        if summary["n"] > 1:
            lower, upper = np.maximum(0, mean - sd), mean + sd
            ax.fill_between(local_edges, np.r_[lower, lower[-1]], np.r_[upper, upper[-1]],
                            step="post", color=color, alpha=0.23, label="Mean +/- 1 sample SD")
        else:
            ax.text(0.99, 0.9, "SD unavailable (n=1)", transform=ax.transAxes, ha="right")
        configure(ax)
        ax.set_title(f"{group}-{group + 9} years (n={summary['n']})", loc="left")
        ax.set_ylabel("Voxel count per subject")
        if index == 0:
            ax.legend(frameon=False, loc="upper right")
        values = matrix[groups[group]][:, bins]
        stats = boxplot_stats(values, whis=1.5)
        ax = axes_box[index, 0]
        ax.bxp(stats, positions=centers, widths=np.diff(local_edges) * 0.68, manage_ticks=False,
               patch_artist=True, showfliers=True,
               boxprops=dict(facecolor=color, alpha=0.35, edgecolor=color),
               medianprops=dict(color="#20252b", linewidth=1.2),
               whiskerprops=dict(color=color, linewidth=0.8), capprops=dict(color=color, linewidth=0.8),
               flierprops=dict(marker=".", markersize=2.5, alpha=0.3, markeredgecolor=color))
        configure(ax)
        ax.set_title(f"{group}-{group + 9} years (n={summary['n']})", loc="left")
        ax.set_ylabel("Voxel count per subject")
    for fig, axes, title, filename in [
        (fig_sd, axes_sd, "Age-group mean counts and between-subject variability", "age_group_mean_std_histograms.jpg"),
        (fig_box, axes_box, "Age-group voxel-bin counts: median, quartiles and 1.5 IQR whiskers", "age_group_boxplots.jpg"),
    ]:
        axes[-1, 0].set_xlabel(f"Voxel relationship value (bin width = {edges[1]-edges[0]:g})")
        fig.suptitle(title, y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.975))
        fig.savefig(output_dir / filename, dpi=dpi)
        plt.close(fig)
    return summaries


def main():
    from voxel_histograms import PROJECT_DIR, collect_histograms

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR.parent / "masked_wm_data_combined_mask")
    parser.add_argument("--age-csv", type=Path, default=PROJECT_DIR.parent / "paitient_age_only.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs")
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()
    _, matrix, edges, groups, _, _, _ = collect_histograms(args.data_dir, args.age_csv, width=.05)
    render_age_variation(matrix, edges, groups, args.output_dir, args.dpi)


if __name__ == "__main__":
    main()
