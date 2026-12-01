"""One depth-vs-age-significance scatter plot per JHU white-matter label.

Four-group Welch ANOVA on individual subject values at ORIGINAL voxel centers.
BH-FDR is applied ONCE across all eligible voxels in the requested label set.
Tricubic surface depth is geometry only and does not interpolate observations.
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from voxel_depth import calculate_depth
from voxel_histograms import PROJECT_DIR
from voxel_spatial_blocks import BLOCK_COLORS, block_caption, draw_spatial_static, partition_blocks


AGE_LABELS = ("50-59", "60-69", "70-79", "80+")
THRESHOLD = -np.log10(0.05)


def welch_voxels(values, ages):
    """Independent subjects in rows, fixed voxel coordinates in columns.

    Zero/nonfinite observations excluded separately at each voxel. Every group
    needs >=2 observations and positive sample variance for Welch. Identical
    constants across ALL groups receive F=0,p=1; other zero-variance cases are
    explicitly untestable rather than silently assigned a significant p value.
    """
    values, ages = np.asarray(values, dtype=float), np.asarray(ages, dtype=float)
    if values.ndim != 2 or ages.shape != (len(values),):
        raise ValueError("Expected subject x voxel data and one age per subject")
    v = values.shape[1]
    means, variances, counts, groups = [], [], [], []
    for start in (50, 60, 70, 80):
        selection = np.isfinite(ages) & (ages >= start)
        if start < 80:
            selection &= ages < start+10
        original = values[selection]
        valid = np.isfinite(original) & (original != 0)
        clean = np.where(valid, original, 0)
        n = valid.sum(axis=0)
        mean = np.divide(clean.sum(axis=0), n, out=np.full(v, np.nan), where=n > 0)
        residual = np.where(valid, clean-mean, 0)
        variance = np.divide(np.sum(residual**2, axis=0), n-1,
                             out=np.full(v, np.nan), where=n > 1)
        # Exact constant columns should not become tiny variances through summation.
        minimum = np.min(np.where(valid, original, np.inf), axis=0) if len(original) else np.full(v, np.inf)
        maximum = np.max(np.where(valid, original, -np.inf), axis=0) if len(original) else np.full(v, -np.inf)
        constant = (n > 1) & (minimum == maximum)
        variance[constant] = 0
        mean[constant] = minimum[constant]
        means.append(mean)
        variances.append(variance)
        counts.append(n)
        groups.append(np.where(valid, original, np.nan))
    means, variances, counts = np.stack(means), np.stack(variances), np.stack(counts)
    enough = np.all(counts >= 2, axis=0)
    regular = enough & np.all(np.isfinite(variances) & (variances > 0), axis=0)
    identical = enough & np.all(variances == 0, axis=0) & np.all(means == means[0], axis=0)
    f, p = np.full(v, np.nan), np.full(v, np.nan)
    status = np.full(v, "insufficient_group_n", dtype="U32")
    status[enough] = "zero_group_variance"
    if np.any(regular):
        result = stats.f_oneway(*[group[:, regular] for group in groups], axis=0,
                               equal_var=False, nan_policy="omit")
        f[regular], p[regular], status[regular] = result.statistic, result.pvalue, "ok"
    f[identical], p[identical], status[identical] = 0, 1, "identical_constants"
    failed = regular & (~np.isfinite(f) | ~np.isfinite(p) | (p < 0) | (p > 1))
    f[failed], p[failed], status[failed] = np.nan, np.nan, "numerical_failure"
    return dict(mean=means, sample_sd=np.sqrt(variances), n=counts,
                welch_f=f, p=p, test_status=status)


def corrected_scores(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or np.any(np.isfinite(p) & ((p < 0) | (p > 1))):
        raise ValueError("Expected 1D p values in [0,1] or NaN for untestable voxels")
    if np.isinf(p).any():
        raise ValueError("Infinite p values are invalid")
    eligible = np.isfinite(p)
    q, score = np.full_like(p, np.nan), np.full_like(p, np.nan)
    if eligible.any():
        q[eligible] = stats.false_discovery_control(p[eligible], method="bh")
        score[eligible] = -np.log10(np.maximum(q[eligible], np.finfo(float).tiny))
    return q, score


def render(output_dir, arrays, metadata, dpi=160):
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    (output_dir / "plots").mkdir(exist_ok=True)
    scores = arrays["score"]
    finite = np.isfinite(scores)
    ymax = max(3., float(np.ceil(scores[finite].max()))) if finite.any() else 3.
    xmax = max(1., float(np.ceil(arrays["depth_mm"].max()*2)/2))
    for label in metadata["labels"]:
        selection = arrays["label_ids"] == label
        indices = np.flatnonzero(selection)
        eligible = selection & finite
        name = metadata["names_zh"][str(label)]
        block_ids, bounds = partition_blocks(arrays["coordinates_mm"][indices])
        fig = plt.figure(figsize=(13.2, 6.4))
        ax = fig.add_subplot(121)
        space = fig.add_subplot(122, projection="3d")
        for block, color in enumerate(BLOCK_COLORS, 1):
            selected = indices[block_ids == block]
            non = selected[np.isfinite(scores[selected]) & (arrays["q"][selected] >= .05)]
            sig = selected[np.isfinite(scores[selected]) & (arrays["q"][selected] < .05)]
            ax.scatter(arrays["depth_mm"][non], scores[non], s=14, color=color, alpha=.25, linewidths=0)
            ax.scatter(arrays["depth_mm"][sig], scores[sig], s=17, color=color, alpha=.85, edgecolors="#263238", linewidths=.25)
            ax.scatter([], [], s=25, color=color, label=f"B{block} {block_caption(block)}")
        ax.axhline(THRESHOLD, color="#2e6d9c", linestyle="--", linewidth=1.2, label="q = 0.05；S ≈ 1.301")
        ax.set(xlabel="Voxel 距重建表面深度（mm）", ylabel="四組平均差異顯著性分數 S = −log₁₀(q)",
               title="依空間區塊配色的深度 × 顯著性分數",
               xlim=(0, xmax), ylim=(0, ymax*1.05))
        ax.legend(frameon=False, fontsize=8, ncol=2)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        draw_spatial_static(space, arrays["coordinates_mm"][indices], block_ids, bounds, scores[indices], arrays["q"][indices])
        fig.suptitle(f"Label {label}：{name}｜2 × 2 × 2 空間分區\n{eligible.sum()}／{len(indices)} 個 voxel 可檢定；全 {metadata['tested_voxels']:,} voxel 共同 BH-FDR", fontsize=13)
        fig.text(0.5, 0.045, "深色黑框：q < 0.05；淡色：未顯著；3D 叉號：無法檢定。xyz 高／低相對於各標籤 mm 範圍中點。", ha="center", fontsize=9)
        fig.text(0.5, 0.014, "50–59、60–69、70–79、80+；每點一個原始 voxel；分數不表示效應大小或方向；未調整共變項", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.08, 1, .9))
        filename = f"label_{label:02}_depth_significance.jpg"
        fig.savefig(output_dir / "plots" / filename, dpi=dpi)
        plt.close(fig)


def welch_by_label(values, ages, label_ids):
    """Apply four-group Welch per voxel, then correct across the full input family."""
    arrays = dict(mean=np.empty((4, len(label_ids))), sample_sd=np.empty((4, len(label_ids))),
                  n=np.empty((4, len(label_ids)), dtype=int), welch_f=np.empty(len(label_ids)),
                  p=np.empty(len(label_ids)), test_status=np.empty(len(label_ids), dtype="U32"))
    for label in np.unique(label_ids):
        selected = label_ids == label
        result = welch_voxels(values[:, selected], ages)
        for key in ("mean", "sample_sd", "n"):
            arrays[key][:, selected] = result[key]
        for key in ("welch_f", "p", "test_status"):
            arrays[key][selected] = result[key]
    arrays["q"], arrays["score"] = corrected_scores(arrays["p"])
    return arrays


def run(data_dir, age_csv, atlas_path, xml_path, output_dir, labels=tuple(range(1, 51)), factor=4, dpi=160):
    from voxel_age_association import read_subjects

    labels = list(labels)
    atlas, regions, ids, coordinates, subjects, values = read_subjects(data_dir, age_csv, atlas_path, xml_path, labels)
    ages = np.array([subject["age_years"] for subject in subjects])
    arrays = welch_by_label(values, ages, ids)
    del values
    arrays.update(label_ids=ids, coordinates_ijk0=coordinates,
                  coordinates_mm=nib.affines.apply_affine(atlas.affine, coordinates),
                  depth_mm=np.empty(len(ids)))
    atlas_data = np.asarray(atlas.dataobj)
    for index, label in enumerate(labels, 1):
        selected = ids == label
        depth = calculate_depth(atlas_data == label, atlas.affine, factor)
        np.testing.assert_array_equal(depth["coordinates_ijk0"], coordinates[selected])
        arrays["depth_mm"][selected] = depth["depth_mm"]
        print(f"Depth {index}/{len(labels)}: label {label}", flush=True)
    tested = int(np.isfinite(arrays["p"]).sum())
    metadata = dict(labels=labels, names_zh={str(region["label_id"]): region["name_zh"] for region in regions},
                    subjects=len(subjects), tested_voxels=tested, correction_family_size=tested)
    output_dir.mkdir(parents=True, exist_ok=True)
    render(output_dir, arrays, metadata, dpi)
    return arrays, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR.parent / "masked_wm_data_combined_mask")
    parser.add_argument("--age-csv", type=Path, default=PROJECT_DIR.parent / "paitient_age_only.csv")
    parser.add_argument("--atlas", type=Path, default=PROJECT_DIR.parent / "JHU_ICMB_labels" / "JHU-ICBM-labels-2mm.nii.gz")
    parser.add_argument("--label-xml", type=Path, default=PROJECT_DIR.parent / "JHU_ICMB_labels" / "JHU-labels.xml")
    parser.add_argument("--labels", type=int, nargs="+", default=list(range(1, 51)))
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs" / "voxel_depth_age_significance")
    parser.add_argument("--depth-factor", type=int, default=4)
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()
    run(args.data_dir, args.age_csv, args.atlas, args.label_xml, args.output_dir,
        args.labels, args.depth_factor, args.dpi)


if __name__ == "__main__":
    main()
