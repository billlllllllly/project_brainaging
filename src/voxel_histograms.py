"""Plot individual and decade-averaged voxel histograms using MRIDATA."""

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from MRI_loader import MRIDATA
from age_variation import render_age_variation


PROJECT_DIR = Path(__file__).resolve().parents[1]
FIGURE_XLIM = (0.0, 2.0)
@dataclass
class SubjectHistogram:
    summary: dict
    first_bin: int
    counts: np.ndarray


def load_ages(path, issues):
    ages, seen, ambiguous = {}, set(), set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"subject_id", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("Age CSV must contain subject_id and label columns")
        for line, row in enumerate(reader, 2):
            subject_id = (row.get("subject_id") or "").strip()
            if subject_id in seen:
                ambiguous.add(subject_id)
                issues.append(dict(filename=path.name, subject_id=subject_id,
                                   issue="duplicate_age_id", detail=f"CSV line {line}"))
                continue
            seen.add(subject_id)
            try:
                age = float(row["label"])
                if not subject_id or not math.isfinite(age) or age < 0:
                    raise ValueError("Expected a subject ID and a finite, nonnegative age")
            except (ValueError, TypeError) as exc:
                issues.append(dict(filename=path.name, subject_id=subject_id,
                                   issue="invalid_age", detail=f"CSV line {line}: {exc}"))
                continue
            ages[subject_id] = age
    for subject_id in ambiguous:
        ages.pop(subject_id, None)
    return ages


def age_group_start(age):
    return int(math.floor(age / 10)) * 10


def bin_edges(first_bin, stop_bin, width):
    # Every subject uses identical, zero-anchored edges for any overlapping bins.
    decimals = max(0, -Decimal(str(width)).as_tuple().exponent)
    return np.round(np.arange(first_bin, stop_bin + 1, dtype=np.int64) * width, decimals)


def histogram_values(values, width):
    first, stop = histogram_bounds(values.min(), values.max(), width)
    counts, _ = np.histogram(values, bins=bin_edges(first, stop, width))
    if int(counts.sum()) != values.size:
        raise ValueError("Histogram counts do not match the retained voxel count")
    return first, counts


def histogram_bounds(minimum, maximum, width):
    first = math.floor(float(minimum) / width)
    stop = math.floor(float(maximum) / width) + 1
    # Floating point division can round a value immediately below an edge up.
    while bin_edges(first, first, width)[0] > minimum:
        first -= 1
    while bin_edges(stop, stop, width)[0] <= maximum:
        stop += 1
    return first, stop


def common_bin_edges(files, width=0.05):
    """Compute zero-anchored bins from the input volumes, including the display range."""
    first, stop = 0, math.ceil(FIGURE_XLIM[1] / width)
    for path in files:
        values = MRIDATA(str(path)).mri_array
        retained = values[np.isfinite(values) & (values != 0)]
        if retained.size:
            low, high = histogram_bounds(retained.min(), retained.max(), width)
            first, stop = min(first, low), max(stop, high)
    return bin_edges(first, stop, width)


def analyze_file(path, age, subject_id, width):
    array = MRIDATA(str(path)).mri_array
    finite = np.isfinite(array)
    values = array[finite & (array != 0)]
    group = age_group_start(age) if age is not None else None
    summary = dict(
        filename=path.name, subject_id=subject_id,
        age_years=age if age is not None else "",
        age_group=f"{group}-{group + 9}" if group is not None else "",
        status="ok" if values.size else "no_valid_voxels",
        shape="x".join(map(str, array.shape)), total_voxels=int(array.size),
        excluded_zero_voxels=int(np.count_nonzero(array == 0)),
        excluded_nonfinite_voxels=int(np.count_nonzero(~finite)),
        valid_voxels=int(values.size),
    )
    if not values.size:
        summary.update({name: "" for name in ("min", "max", "mean", "std_population", "median")})
        return SubjectHistogram(summary, 0, np.zeros(0, dtype=np.int64))
    summary.update(min=float(values.min()), max=float(values.max()),
                   mean=float(values.mean()), std_population=float(values.std(ddof=0)),
                   median=float(np.median(values)))
    first, counts = histogram_values(values, width)
    return SubjectHistogram(summary, first, counts)


def align_counts(subject, first, count):
    aligned = np.zeros(count, dtype=np.int64)
    if subject.counts.size:
        start = subject.first_bin - first
        aligned[start:start + subject.counts.size] = subject.counts
    return aligned


def jpg_name(filename):
    for suffix in (".nii.gz", ".nii"):
        if filename.lower().endswith(suffix):
            return filename[:-len(suffix)] + ".jpg"
    return filename + ".jpg"


def style_axes(ax, ylabel):
    ax.set(xlabel="Voxel value", ylabel=ylabel, xlim=FIGURE_XLIM)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=12))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def smooth_curve(counts, edges, sigma_bins=1.0):
    """Smooth raw bin counts; retain count units and avoid negative overshoot."""
    smoothed = gaussian_filter1d(np.asarray(counts, dtype=float), sigma=sigma_bins, mode="reflect")
    centers = (edges[:-1] + edges[1:]) / 2
    # Extend only to the outer bin edges, rather than extrapolating a spline.
    nodes = np.concatenate(([edges[0]], centers, [edges[-1]]))
    values = np.concatenate(([smoothed[0]], smoothed, [smoothed[-1]]))
    x = np.linspace(edges[0], edges[-1], max(401, len(counts) * 12 + 1))
    return x, PchipInterpolator(nodes, values, extrapolate=False)(x)


def render_curves(subjects, matrix, edges, groups, means, output_dir, width, dpi, sigma_bins, issues):
    hist_dir = output_dir / "histograms"
    hist_dir.mkdir(parents=True, exist_ok=True)
    if groups:
        render_age_variation(matrix, edges, groups, output_dir, dpi)
    fig, ax = plt.subplots(figsize=(11, 6))
    styles = ["-", "--", "-.", ":"]
    for i, group in enumerate(sorted(groups)):
        options = dict(linewidth=1.8, color=plt.get_cmap("tab10")(i % 10),
                       linestyle=styles[(i // 10) % 4], label=f"{group}-{group + 9} years (n={len(groups[group])})")
        if sigma_bins:
            curve_x, curve_y = smooth_curve(means[group], edges, sigma_bins)
            ax.plot(curve_x, curve_y, **options)
        else:
            ax.stairs(means[group], edges, baseline=None, **options)
    style_axes(ax, f"Mean smoothed voxel count per {width:g} bin" if sigma_bins else "Mean voxel count per subject")
    ax.set_title(f"Smooth voxel distributions by age group (smoothing sigma = {width * sigma_bins:g})" if sigma_bins
                 else f"Mean voxel histograms by age group (bin width = {width:g})")
    if groups:
        ax.legend(title="Age group", frameon=False)
    else:
        ax.text(0.5, 0.5, "No subjects with valid voxels and age", transform=ax.transAxes, ha="center")
    fig.tight_layout()
    fig.savefig(output_dir / "age_group_mean_histograms.jpg", dpi=dpi)
    plt.close(fig)

    # Reuse plot artists; MRI volumes are never kept in memory.
    fig, ax = plt.subplots(figsize=(11, 6))
    if sigma_bins:
        line, = ax.plot([], [], color="#3569a8", linewidth=2)
    else:
        bars = ax.bar(edges[:-1], np.zeros(len(edges) - 1), width=np.diff(edges),
                      align="edge", color="#3569a8", edgecolor="none")
    style_axes(ax, f"Smoothed voxel count per {width:g} bin" if sigma_bins else "Voxel count")
    ax.set_title("Smooth voxel distribution" if sigma_bins else "Individual voxel histogram")
    title = fig.suptitle("", fontsize=9)
    annotation = ax.text(0.98, 0.96, "", transform=ax.transAxes, ha="right", va="top", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    plots_written = 0
    for index, subject in enumerate(subjects):
        counts = matrix[index]
        if sigma_bins:
            curve_x, curve_y = smooth_curve(counts, edges, sigma_bins)
            line.set_data(curve_x, curve_y)
            peak = float(curve_y.max())
        else:
            for bar, count in zip(bars, counts):
                bar.set_height(count)
            peak = float(counts.max())
        ax.set_ylim(0, max(1, peak * 1.15))
        title.set_text(subject.summary["filename"])
        age = subject.summary["age_years"]
        annotation.set_text(f"Age: {age:g} years\n" if age != "" else "Age: unavailable\n")
        detail = f"Smoothing sigma: {width * sigma_bins:g}" if sigma_bins else f"Bin width: {width:g}"
        annotation.set_text(annotation.get_text() + f"Nonzero finite voxels: {subject.summary['valid_voxels']:,}\n{detail}")
        try:
            fig.savefig(hist_dir / jpg_name(subject.summary["filename"]), dpi=dpi)
            plots_written += 1
        except Exception as exc:
            issues.append(dict(filename=subject.summary["filename"], subject_id=subject.summary["subject_id"],
                               issue="plot_error", detail=str(exc)))
        if index == 0 or (index + 1) % 100 == 0 or index + 1 == len(subjects):
            print(f"Plotted {index + 1}/{len(subjects)} individuals", flush=True)
    plt.close(fig)
    return plots_written


def collect_histograms(data_dir, age_csv, width):
    if not math.isfinite(width) or width <= 0:
        raise ValueError("Bin width must be finite and positive")
    files = sorted(p for p in data_dir.iterdir()
                   if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz")))
    if not files:
        raise ValueError(f"No NIfTI files found in {data_dir}")
    issues, subjects, failed = [], [], 0
    ages = load_ages(age_csv, issues)
    for index, path in enumerate(files, 1):
        match = re.search(r"sub-(ACN\d+)", path.name)
        subject_id = match.group(1) if match else ""
        age = ages.get(subject_id)
        if age is None:
            issues.append(dict(filename=path.name, subject_id=subject_id,
                               issue="missing_age", detail="Excluded from decade averages"))
        try:
            subject = analyze_file(path, age, subject_id, width)
        except Exception as exc:
            issues.append(dict(filename=path.name, subject_id=subject_id,
                               issue="read_or_analysis_error", detail=str(exc)))
            failed += 1
        else:
            subjects.append(subject)
            if subject.summary["excluded_nonfinite_voxels"]:
                issues.append(dict(filename=path.name, subject_id=subject_id,
                                   issue="nonfinite_voxels", detail=str(subject.summary["excluded_nonfinite_voxels"])))
            if not subject.counts.size:
                issues.append(dict(filename=path.name, subject_id=subject_id,
                                   issue="no_valid_voxels", detail="Empty personal histogram; excluded from decade averages"))
        if index == 1 or index % 100 == 0 or index == len(files):
            print(f"Analyzed {index}/{len(files)} files", flush=True)

    nonempty = [s for s in subjects if s.counts.size]
    first = min(s.first_bin for s in nonempty) if nonempty else 0
    stop = max(s.first_bin + s.counts.size for s in nonempty) if nonempty else 1
    edges = bin_edges(first, stop, width)
    matrix = np.array([align_counts(s, first, stop - first) for s in subjects], dtype=np.int64)
    groups = {}
    for index, subject in enumerate(subjects):
        age = subject.summary["age_years"]
        if age != "" and subject.counts.size:
            groups.setdefault(age_group_start(age), []).append(index)
    return subjects, matrix, edges, groups, issues, len(files), failed


def run(data_dir, age_csv, output_dir, width=0.05, dpi=160, sigma_bins=0.0):
    if not math.isfinite(sigma_bins) or sigma_bins < 0:
        raise ValueError("Smoothing sigma must be finite and nonnegative (0 disables smoothing)")
    subjects, matrix, edges, groups, issues, file_count, failed = collect_histograms(data_dir, age_csv, width)
    means = {group: matrix[indices].mean(axis=0) for group, indices in groups.items()}
    plots_written = render_curves(subjects, matrix, edges, groups, means, output_dir, width, dpi, sigma_bins, issues)
    if plots_written != len(subjects):
        raise RuntimeError(f"Saved {plots_written} of {len(subjects)} individual plots")
    metadata = dict(
        source_data_dir=str(data_dir.resolve()), source_age_csv=str(age_csv.resolve()),
        bin_width=width, bin_left=float(edges[0]), bin_right=float(edges[-1]),
        figure_xlim=list(FIGURE_XLIM),
        figure_style="Gaussian-smoothed bin counts with shape-preserving cubic interpolation" if sigma_bins else "Raw bin counts: individual bars and age-group step curves",
        smoothing_sigma_bins=sigma_bins, smoothing_sigma_voxel_value=width * sigma_bins,
        smoothing_boundary="reflect", smoothing_applies_to="figures only",
        bin_count=len(edges) - 1, bin_rule="left-inclusive, right-exclusive; final edge exceeds all values",
        excluded_values="all exact zeros, NaN, positive/negative infinity",
        std_ddof=0, age_group_width=10,
        age_group_average="arithmetic mean of each subject's raw bin counts; equal subject weights",
        files_found=file_count, files_analyzed=len(subjects), files_failed=failed,
        individual_plots_written=plots_written, issues_count=len(issues),
        groups={f"{g}-{g + 9}": len(groups[g]) for g in sorted(groups)},
        valid_voxels_total=sum(s.summary["valid_voxels"] for s in subjects),
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False), flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR.parent / "masked_wm_data_combined_mask")
    parser.add_argument("--age-csv", type=Path, default=PROJECT_DIR.parent / "paitient_age_only.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs")
    parser.add_argument("--bin-width", type=float, default=0.05)
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--smooth-sigma-bins", type=float, default=0.0,
                        help="Gaussian smoothing sigma in bins (default: 0, no smoothing)")
    args = parser.parse_args()
    run(args.data_dir, args.age_csv, args.output_dir, args.bin_width, args.dpi, args.smooth_sigma_bins)


if __name__ == "__main__":
    main()
