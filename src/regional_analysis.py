"""Plot age-group histograms in fixed physical regions."""

import argparse
import itertools
import math
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from MRI_loader import MRIDATA
from voxel_histograms import PROJECT_DIR, common_bin_edges, load_ages


def make_blocks(shape, affine, cube_mm=40):
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.allclose(affine[:3, :3], np.diag(np.diag(affine[:3, :3])), atol=1e-6):
        raise ValueError("Oblique images require resampling before axis-aligned cube analysis")
    if not np.isfinite(cube_mm) or cube_mm <= 0:
        raise ValueError("Cube edge length must be positive")
    voxels = np.rint(cube_mm / spacing).astype(int)
    if np.any(voxels < 1) or not np.allclose(voxels * spacing, cube_mm):
        raise ValueError("Cube length must be an integer multiple of each voxel spacing")
    grid = tuple(math.ceil(shape[i] / voxels[i]) for i in range(3))
    blocks = []
    for index in itertools.product(*(range(n) for n in grid)):
        start = np.array(index) * voxels
        stop = np.minimum(start + voxels, shape)
        corners = [affine @ np.r_[corner, 1] for corner in itertools.product(*zip(start - 0.5, stop - 0.5))]
        world = np.array(corners)[:, :3]
        blocks.append(dict(id=f"x{index[0]+1}_y{index[1]+1}_z{index[2]+1}", index=list(index),
                           start=start.tolist(), stop=stop.tolist(),
                           mm_low=world.min(axis=0).tolist(), mm_high=world.max(axis=0).tolist(),
                           boundary_partial=bool(np.any(stop - start != voxels))))
    return blocks, grid, voxels


def summarize_volume(array, blocks, edges):
    histograms = np.zeros((len(blocks), len(edges) - 1), dtype=np.uint32)
    totals = np.zeros(len(blocks), dtype=np.uint32)
    means = np.full(len(blocks), np.nan)
    stats = []
    for index, block in enumerate(blocks):
        region = array[tuple(slice(a, b) for a, b in zip(block["start"], block["stop"]))]
        values = region[np.isfinite(region) & (region != 0)]
        totals[index] = values.size
        row = dict(block_id=block["id"], total_voxels=int(region.size), valid_voxels=int(values.size),
                   excluded_zero_voxels=int(np.count_nonzero(region == 0)),
                   excluded_nonfinite_voxels=int(np.count_nonzero(~np.isfinite(region))))
        if values.size:
            counts, _ = np.histogram(values, edges)
            if counts.sum() != values.size:
                raise ValueError("Regional values exceed saved full-range bins; check the input data")
            histograms[index] = counts
            means[index] = values.mean()
            row.update(min=float(values.min()), max=float(values.max()), mean=float(means[index]),
                       std_population=float(values.std(ddof=0)), median=float(np.median(values)))
        else:
            row.update({key: "" for key in ("min", "max", "mean", "std_population", "median")})
        stats.append(row)
    expected = np.count_nonzero(np.isfinite(array) & (array != 0))
    if int(totals.sum()) != expected or int(histograms.sum()) != expected:
        raise ValueError("Cube partition must count every valid voxel exactly once")
    return histograms, totals, means, stats


def aggregate_regions(histograms, totals, means, members):
    valid = totals[members] > 0
    n = valid.sum(axis=0)
    raw = histograms[members].sum(axis=0, dtype=np.float64)
    raw = np.divide(raw, n[:, None], out=np.zeros_like(raw), where=n[:, None] > 0)
    fractions = np.divide(histograms[members].astype(float), totals[members, :, None],
                          out=np.zeros(histograms[members].shape, dtype=float),
                          where=totals[members, :, None] > 0)
    fractions = np.divide(fractions.sum(axis=0), n[:, None], out=np.zeros_like(raw), where=n[:, None] > 0)
    avg_mean = np.divide(np.nansum(means[members], axis=0), n,
                         out=np.full(n.shape, np.nan, dtype=float), where=n > 0)
    avg_total = np.divide(totals[members].sum(axis=0), n,
                          out=np.zeros(n.shape, dtype=float), where=n > 0)
    return dict(n=n, mean=avg_mean, histogram=raw, proportion=fractions, mean_valid_voxels=avg_total)


def save_plots(output_dir, cube_mm, blocks, edges, groups):
    for index, block in enumerate(blocks):
        series = [(age, group) for age, group in groups.items() if group["n"][index]]
        if not series:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for age, group in series:
            label = f'{age}–{age + 9} (n={group["n"][index]})'
            axes[0].stairs(group["histogram"][index], edges, label=label)
            axes[1].stairs(group["proportion"][index], edges, label=label)
        for ax, ylabel in zip(axes, ("Mean voxel count", "Mean voxel proportion")):
            ax.set(xlabel="Voxel value", ylabel=ylabel, xlim=(0, 2))
            ax.legend(frameon=False)
        fig.suptitle(f'{cube_mm:g} mm region {block["id"]}')
        fig.tight_layout()
        fig.savefig(output_dir / f'{block["id"]}.jpg', dpi=160)
        plt.close(fig)


def run(data_dir, age_csv, output_dir, cube_mm=40):
    files = sorted(p for p in data_dir.iterdir() if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz")))
    if not files:
        raise ValueError("No MRI files found")
    output_dir.mkdir(parents=True, exist_ok=True)
    reference = nib.load(str(files[0]))
    if len(reference.shape) != 3:
        raise ValueError("Cube analysis expects 3D images")
    blocks, _, _ = make_blocks(reference.shape, reference.affine, cube_mm)
    edges = common_bin_edges(files)
    histograms = np.zeros((len(files), len(blocks), len(edges)-1), dtype=np.uint32)
    totals = np.zeros((len(files), len(blocks)), dtype=np.uint32)
    means = np.full((len(files), len(blocks)), np.nan)
    issues, subjects = [], []
    ages = load_ages(age_csv, issues)
    for index, path in enumerate(files):
        match = re.search(r"sub-(ACN\d+)", path.name)
        subject_id = match.group(1) if match else path.stem
        try:
            image = nib.load(str(path))
            if image.shape != reference.shape or not np.allclose(image.affine, reference.affine, atol=1e-5, rtol=0):
                raise ValueError("Image grid disagrees with the reference grid")
            counts, sizes, avg, _ = summarize_volume(MRIDATA(str(path)).mri_array, blocks, edges)
        except Exception as exc:
            print(f"Skipping {path.name}: {exc}", flush=True)
            continue
        row_index = len(subjects)
        histograms[row_index], totals[row_index], means[row_index] = counts, sizes, avg
        subjects.append(ages.get(subject_id))
        if index == 0 or (index + 1) % 100 == 0 or index + 1 == len(files):
            print(f"Regional analysis {index+1}/{len(files)}", flush=True)
    histograms, totals, means = histograms[:len(subjects)], totals[:len(subjects)], means[:len(subjects)]
    groups = {}
    for g in sorted({int(age // 10) * 10 for age in subjects if age is not None}):
        members = [i for i, age in enumerate(subjects) if age is not None and int(age // 10) * 10 == g]
        groups[g] = aggregate_regions(histograms, totals, means, members)
    if not groups:
        raise ValueError("No valid subjects with ages for regional plotting")
    save_plots(output_dir, cube_mm, blocks, edges, groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR.parent / "masked_wm_data_combined_mask")
    parser.add_argument("--age-csv", type=Path, default=PROJECT_DIR.parent / "paitient_age_only.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs" / "regions")
    parser.add_argument("--cube-mm", type=float, default=40)
    args = parser.parse_args()
    run(args.data_dir, args.age_csv, args.output_dir, args.cube_mm)


if __name__ == "__main__":
    main()
