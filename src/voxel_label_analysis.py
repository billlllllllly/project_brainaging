"""指定 JHU 標籤內，每個標準空間 voxel 的跨受試者與四組年齡分析。"""

import argparse
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from MRI_loader import MRIDATA
from jhu_label_histograms import read_atlas, jhu_age_group_label
from voxel_histograms import PROJECT_DIR, load_ages
from voxel_depth import calculate_depth


AGE_STARTS = (50, 60, 70, 80)


def analyze_values(values, ages):
    """Calculate the mean, sample SD and subject count at each plotted voxel."""
    if values.ndim != 2 or ages.shape != (len(values),):
        raise ValueError("Expected subject x voxel values and one age per subject")
    if not np.any(np.isfinite(values) & (values != 0)):
        raise ValueError("Selected label has no valid values")
    groups = []
    for start in AGE_STARTS:
        selected = np.isfinite(ages) & (ages >= start)
        if start < 80:
            selected &= ages < start + 10
        members = values[selected]
        valid = np.isfinite(members) & (members != 0)
        n = valid.sum(axis=0)
        total = np.where(valid, members, 0).sum(axis=0)
        mean = np.divide(total, n, out=np.full(values.shape[1], np.nan), where=n > 0)
        residuals = np.where(valid, members - mean, 0)
        variance = np.divide(np.sum(residuals**2, axis=0), n - 1,
                             out=np.full(values.shape[1], np.nan), where=n > 1)
        groups.append(dict(label=jhu_age_group_label(start, 80), cohort_n=int(selected.sum()),
                           n=n, mean=mean, sample_sd=np.sqrt(variance)))
    if not any(group["cohort_n"] for group in groups):
        raise ValueError("No subjects in the four requested age groups")
    return groups

def plot_heatmap(groups, name, output_dir, dpi, depth_mm):
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    voxel_count = len(groups[0]["mean"])
    fig, all_axes = plt.subplots(1, 4, figsize=(13, min(24, max(5, voxel_count*0.025))),
                                 sharey=True, gridspec_kw={"width_ratios": [0.32, 1, 1, 1]})
    side = all_axes[0]
    depth_image = side.imshow(depth_mm[:, None], aspect="auto", interpolation="nearest",
                             cmap="Blues", vmin=0, vmax=max(float(depth_mm.max()), 1e-9))
    side.set_title("距表面深度")
    side.set_xticks([])
    side.set_xlabel("mm；越深藍越深入", fontsize=9)
    fig.colorbar(depth_image, ax=side, fraction=0.14, pad=0.09).set_label("mm")
    side.set_ylabel("Voxel 編號（依 k、j、i 空間順序）")
    axes = all_axes[1:]
    for ax, metric, caption, limit in zip(axes, ["mean", "sample_sd", "n"],
                                        ["關係數值平均", "跨受試者樣本標準差", "有效受試者人數"], [2, None, None]):
        matrix = np.column_stack([g[metric] for g in groups]).astype(float)
        cmap = plt.get_cmap("viridis").with_extremes(bad="#cccccc")
        image = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", interpolation="nearest",
                          cmap=cmap, vmin=0, vmax=limit)
        ax.set_title(caption)
        ax.set_xticks(range(4), [g["label"] for g in groups], rotation=35)
        ax.set_xlabel("年齡組")
        ticks = np.unique(np.linspace(0, voxel_count-1, min(12, voxel_count)).astype(int))
        ax.set_yticks(ticks, (ticks+1).tolist())
        fig.colorbar(image, ax=ax, fraction=0.045, pad=0.04)
    fig.suptitle(f"{name}：逐 voxel 的年齡組統計", fontsize=15)
    fig.text(0.5, 0.01, "每列為一個固定座標；灰色為無資料／SD 不足兩人。平均色階固定 [0,2]，完整統計保留超出範圍的值。", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.965))
    fig.savefig(output_dir / "voxel_age_heatmap.jpg", dpi=dpi)
    plt.close(fig)


def run(label, data_dir, age_csv, atlas_path, xml_path, output_dir, dpi=160, depth_factor=4):
    if label <= 0:
        raise ValueError("Choose a named positive atlas label; label 0 is unclassified")
    atlas, regions = read_atlas(atlas_path, xml_path, [label])
    region = regions[0]
    coordinates = np.column_stack(np.unravel_index(region["indices"], atlas.shape))
    order = np.lexsort((coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]))
    coordinates, indices = coordinates[order], region["indices"][order]
    files = sorted(p for p in data_dir.iterdir() if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz")))
    if not files:
        raise ValueError("No NIfTI images found")
    ages_by_id = load_ages(age_csv, [])
    values = np.empty((len(files), len(indices)), dtype=np.float64)
    ages = np.full(len(files), np.nan)
    for index, path in enumerate(files):
        image = nib.load(str(path))
        if image.shape != atlas.shape or not np.allclose(image.affine, atlas.affine, atol=1e-5, rtol=0):
            raise ValueError(f"Atlas and subject grids differ: {path.name}")
        match = re.search(r"sub-(ACN\d+)", path.name)
        subject_id = match.group(1) if match else path.stem
        ages[index] = ages_by_id.get(subject_id, np.nan)
        values[index] = MRIDATA(str(path)).mri_array.ravel()[indices]
        if index == 0 or (index+1) % 100 == 0 or index+1 == len(files):
            print(f"Voxel analysis {index+1}/{len(files)}", flush=True)
    groups = analyze_values(values, ages)
    metadata = dict(label_id=label, region_name_zh=region["name_zh"], shape=list(atlas.shape),
                    atlas_voxels=len(indices), subjects=len(files),
                    cohort_n={group["label"]: group["cohort_n"] for group in groups})
    save_plot(atlas, coordinates, groups, metadata, output_dir, dpi, depth_factor)
    return metadata


def save_plot(atlas, coordinates, groups, metadata, output_dir, dpi, depth_factor):
    label = metadata["label_id"]
    depth = calculate_depth(np.asarray(atlas.dataobj) == label, atlas.affine, depth_factor)
    np.testing.assert_array_equal(depth["coordinates_ijk0"], coordinates,
                                  err_msg="Plotted and depth-calculation coordinates differ")
    output_dir.mkdir(parents=True, exist_ok=True)
    name = f"標籤 {label}：{metadata['region_name_zh']}"
    plot_heatmap(groups, name, output_dir, dpi, depth["depth_mm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", type=int, required=True)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR.parent / "masked_wm_data_combined_mask")
    parser.add_argument("--age-csv", type=Path, default=PROJECT_DIR.parent / "paitient_age_only.csv")
    parser.add_argument("--atlas", type=Path, default=PROJECT_DIR.parent / "JHU_ICMB_labels" / "JHU-ICBM-labels-2mm.nii.gz")
    parser.add_argument("--label-xml", type=Path, default=PROJECT_DIR.parent / "JHU_ICMB_labels" / "JHU-labels.xml")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--depth-factor", type=int, default=4, help="Tricubic surface grid densification (default 4: 2 mm -> 0.5 mm)")
    args = parser.parse_args()
    output_dir = args.output_dir or PROJECT_DIR / "outputs" / "voxel_labels" / f"label_{args.label}"
    run(args.label, args.data_dir, args.age_csv, args.atlas, args.label_xml,
        output_dir, args.dpi, args.depth_factor)


if __name__ == "__main__":
    main()
