"""Callosal distributions and subject-level age association plots from MRI inputs."""
import argparse
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from voxel_age_association import read_subjects
from voxel_histograms import PROJECT_DIR, bin_edges, histogram_bounds


STARTS = (50, 60, 70, 80)
CAPTIONS = ("50-59", "60-69", "70-79", "80+")


def bh_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected finite p values between 0 and 1")
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1]
    result = np.empty_like(p)
    result[order] = np.minimum(1, adjusted)
    return result


def subject_summary(values):
    valid = values[np.isfinite(values) & (values != 0)]
    if not len(valid):
        raise ValueError("Empty callosal region")
    q1, median, q3, p90 = np.percentile(valid, [25, 50, 75, 90])
    return dict(valid_voxels=len(valid), excluded_zero_voxels=int((values == 0).sum()),
                excluded_nonfinite_voxels=int((~np.isfinite(values)).sum()),
                mean=float(valid.mean()), median=float(median), q1=float(q1), q3=float(q3), p90=float(p90),
                fraction_above_1=float((valid > 1).mean()), fraction_above_2=float((valid > 2).mean()),
                mean_at_most_2=float(valid[valid <= 2].mean()), min=float(valid.min()), max=float(valid.max()))


def selections(ages):
    return [(ages >= a) & ((ages < a+10) if a < 80 else True) for a in STARTS]


def run(data_dir, age_csv, atlas_path, xml_path, output_dir, labels=tuple(range(1, 51)), dpi=160):
    callosal_labels = (3, 4, 5)
    if not set(callosal_labels) <= set(labels):
        raise ValueError("The atlas family must include callosal labels 3, 4 and 5")
    _, regions, ids, _, subjects, values = read_subjects(data_dir, age_csv, atlas_path, xml_path, list(labels))
    ages = np.array([subject["age_years"] for subject in subjects])
    masks = selections(ages)
    names = {region["label_id"]: region["name_zh"] for region in regions}
    mean_values, correlations, p_values = {}, [], []
    for label in labels:
        observations = values[:, ids == label]
        valid = np.isfinite(observations) & (observations != 0)
        n = valid.sum(axis=1)
        means = np.divide(np.where(valid, observations, 0).sum(axis=1), n,
                          out=np.full(len(ages), np.nan), where=n > 0)
        mean_values[label] = means
        keep = np.isfinite(means)
        if keep.sum() >= 3 and np.ptp(means[keep]) > 0 and np.ptp(ages[keep]) > 0:
            rho, p = stats.spearmanr(ages[keep], means[keep])
        else:
            rho, p = np.nan, np.nan
        correlations.append(rho)
        p_values.append(p)
    eligible = np.isfinite(p_values)
    q_values = np.full(len(labels), np.nan)
    q_values[eligible] = bh_adjust(np.asarray(p_values)[eligible])
    association = dict(zip(labels, zip(correlations, q_values)))

    callosal = values[:, np.isin(ids, callosal_labels)]
    retained = callosal[np.isfinite(callosal) & (callosal != 0)]
    if not retained.size:
        raise ValueError("No valid voxels for callosal plots")
    low, high = histogram_bounds(retained.min(), retained.max(), .05)
    edges = bin_edges(min(0, low), max(40, high), .05)
    visible = np.flatnonzero((edges[:-1] >= 0) & (edges[1:] <= 2 + 1e-12))
    plot_edges = edges[visible[0]:visible[-1] + 2]
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharex=True, layout="constrained")
    for column, label in enumerate(callosal_labels):
        for group, (caption, mask) in enumerate(zip(CAPTIONS, masks)):
            proportions = []
            for row in values[mask][:, ids == label]:
                valid = row[np.isfinite(row) & (row != 0)]
                if valid.size:
                    counts, _ = np.histogram(valid, edges)
                    proportions.append(counts / valid.size)
            if not proportions:
                continue
            mean = np.mean(proportions, axis=0)
            color = plt.get_cmap("tab10")(group)
            axes[0, column].stairs(mean[visible], plot_edges, baseline=None, color=color,
                                   label=f"{caption} (n={len(proportions)})")
            cumulative = np.r_[0, np.cumsum(mean)]
            axes[1, column].step(plot_edges, cumulative[visible[0]:visible[-1] + 2],
                                 where="post", color=color)
        axes[0, column].set_title(f"Label {label} — {names[label]}")
        if axes[0, column].lines or axes[0, column].patches:
            axes[0, column].legend(frameon=False)
        for ax in axes[:, column]:
            ax.set(xlim=(0, 2), xlabel="Voxel value")
            ax.grid(alpha=.2)
        axes[1, column].set_ylim(0, 1)
    axes[0, 0].set_ylabel("Mean within-subject proportion")
    axes[1, 0].set_ylabel("Mean cumulative proportion")
    fig.suptitle("Corpus callosum — voxel distributions by age")
    fig.savefig(output_dir / "callosal_distributions_and_cdf.jpg", dpi=dpi)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, layout="constrained")
    for ax, label in zip(axes, callosal_labels):
        means = mean_values[label]
        ax.scatter(ages, means, s=8, alpha=.2, color="#777777")
        for center, mask in zip((55, 65, 75, 85), masks):
            group = means[mask & np.isfinite(means)]
            if not group.size:
                continue
            ax.scatter(center, group.mean(), color="#b22222", zorder=3)
            if group.size > 1:
                margin = stats.t.ppf(.975, group.size - 1) * group.std(ddof=1) / np.sqrt(group.size)
                ax.errorbar(center, group.mean(), yerr=margin, capsize=4, color="#b22222")
        rho, q = association[label]
        ax.set(title=f"{names[label]}\nSpearman ρ={rho:.3f}, BH q={q:.3g}", xlabel="Age (years)",
               ylabel="Subject mean voxel value")
        ax.grid(alpha=.2)
    fig.suptitle("Corpus callosum — subject means and age-group 95% confidence intervals")
    fig.savefig(output_dir / "callosal_subject_means_vs_age.jpg", dpi=dpi)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR.parent / "masked_wm_data_combined_mask")
    parser.add_argument("--age-csv", type=Path, default=PROJECT_DIR.parent / "paitient_age_only.csv")
    parser.add_argument("--atlas", type=Path, default=PROJECT_DIR.parent / "JHU_ICMB_labels" / "JHU-ICBM-labels-2mm.nii.gz")
    parser.add_argument("--label-xml", type=Path, default=PROJECT_DIR.parent / "JHU_ICMB_labels" / "JHU-labels.xml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs" / "audit_corpus_callosum")
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()
    run(args.data_dir, args.age_csv, args.atlas, args.label_xml, args.output_dir, dpi=args.dpi)


if __name__ == "__main__":
    main()
