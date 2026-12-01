"""Plot four-group Welch significance using one corrected family and color scale."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import nibabel as nib
import numpy as np

from voxel_age_association import read_subjects
from voxel_depth_age_significance import welch_by_label
from voxel_histograms import PROJECT_DIR


def color_scale(scores):
    finite = scores[np.isfinite(scores)]
    maximum = max(1., float(np.ceil(finite.max()))) if finite.size else 1.
    return Normalize(0., maximum)


def render_jpeg(output_path, label, name, xyz, score, q, norm, dpi):
    tested = np.isfinite(score)
    significant = tested & (q < .05)
    fig = plt.figure(figsize=(11.8, 6.2))
    axes = [fig.add_subplot(121, projection="3d"), fig.add_subplot(122, projection="3d")]
    lo, hi = xyz.min(0), xyz.max(0)
    for ax, selected, title in zip(axes, (tested, significant), ("全部可檢定 voxel", "僅顯示 q < 0.05")):
        ax.scatter(*xyz[selected].T, c=score[selected], cmap="viridis", norm=norm, s=16,
                   alpha=1., edgecolors="none", depthshade=False)
        if ax is axes[0] and (~tested).any():
            ax.scatter(*xyz[~tested].T, color="#89939c", marker="x", s=20, linewidths=.8)
        for axis, low, high in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), lo, hi):
            axis(low-1, high+1)
        ax.set_box_aspect(hi-lo+2)
        ax.view_init(elev=24, azim=-62)
        ax.set(xlabel="x（mm）", ylabel="y（mm）", zlabel="z（mm）", title=f"{title}（{selected.sum()} 個）")
    fig.suptitle(f"Label {label}：{name}\n四組平均差異的校正顯著性分數：原始 voxel 的 3D 色階", fontsize=13)
    fig.subplots_adjust(left=.02, right=.88, bottom=.13, top=.84, wspace=.03)
    color_ax = fig.add_axes([.91, .20, .018, .56])
    colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=color_ax)
    colorbar.set_label("S = −log₁₀(q)；各區共用色階")
    colorbar.ax.axhline(-np.log10(.05), color="#ce3b30", linewidth=1.5)
    fig.text(.5, .065, "紫色低分 → 藍綠 → 黃色高分；q < 0.05 對應 S > 1.301；灰色叉號為無法檢定", ha="center", fontsize=9)
    fig.text(.5, .026, "50–59、60–69、70–79、80+；不內插或平滑分數；高分不表示效應大小或變化方向", ha="center", fontsize=9)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def run(data_dir, age_csv, atlas_path, xml_path, output_dir, labels=None, dpi=160,
        family_labels=tuple(range(1, 51))):
    family_labels = list(family_labels)
    labels = family_labels if labels is None else list(labels)
    if not labels or len(labels) != len(set(labels)) or not set(labels) <= set(family_labels):
        raise ValueError(f"Choose unique labels from {family_labels}")
    atlas, regions, ids, ijk, subjects, values = read_subjects(data_dir, age_csv, atlas_path, xml_path, family_labels)
    ages = np.array([subject["age_years"] for subject in subjects])
    arrays = welch_by_label(values, ages, ids)
    del values
    xyz = nib.affines.apply_affine(atlas.affine, ijk)
    names = {region["label_id"]: region["name_zh"] for region in regions}
    scale = color_scale(arrays["score"])
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plots = output_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    for label in labels:
        selected = ids == label
        render_jpeg(plots / f"label_{label:02}_significance_3d.jpg", label, names[label],
                    xyz[selected], arrays["score"][selected], arrays["q"][selected], scale, dpi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR.parent / "masked_wm_data_combined_mask")
    parser.add_argument("--age-csv", type=Path, default=PROJECT_DIR.parent / "paitient_age_only.csv")
    parser.add_argument("--atlas", type=Path, default=PROJECT_DIR.parent / "JHU_ICMB_labels" / "JHU-ICBM-labels-2mm.nii.gz")
    parser.add_argument("--label-xml", type=Path, default=PROJECT_DIR.parent / "JHU_ICMB_labels" / "JHU-labels.xml")
    parser.add_argument("--family-labels", type=int, nargs="+", default=list(range(1, 51)),
                        help="Label IDs in the multiple-testing family (default: all 50 JHU labels)")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR/"outputs"/"voxel_significance_3d")
    parser.add_argument("--labels", type=int, nargs="+")
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()
    run(args.data_dir, args.age_csv, args.atlas, args.label_xml, args.output_dir,
        args.labels, args.dpi, args.family_labels)


if __name__ == "__main__":
    main()
