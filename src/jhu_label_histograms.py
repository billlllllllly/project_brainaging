"""依 JHU 解剖標籤繪製各年齡組的平均 voxel 計數分佈。"""
# usage:
# python src/jhu_label_histograms.py --labels 7 8 9 10 --output-dir outputs/jhu_labels_7_8_9_10
# note that all of the plot of label are independent and will line up horizonally

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

from age_variation import group_summary
from voxel_histograms import PROJECT_DIR, age_group_start, common_bin_edges, load_ages


CHINESE_NAMES = json.loads(Path(__file__).with_name("label_names_zh.json").read_text(encoding="utf-8"))


def jhu_age_group_start(age, age_top_code=None):
    if age_top_code is not None and (age_top_code < 10 or age_top_code % 10):
        raise ValueError("Age top code must be a positive multiple of 10")
    decade = age_group_start(age)
    return min(decade, age_top_code) if age_top_code is not None else decade


def jhu_age_group_label(group, age_top_code=None):
    return f"{group}+" if group == age_top_code else f"{group}-{group+9}"


def read_atlas(path, xml_path, labels):
    image = nib.load(str(path))
    values = image.get_fdata()
    if values.ndim != 3 or not np.isfinite(values).all() or not np.equal(values, np.rint(values)).all():
        raise ValueError("Atlas must be a finite 3D integer label image")
    names = {int(node.attrib["index"]): (node.text or "").strip()
             for node in ET.parse(xml_path).findall("./data/label")}
    regions = []
    for label in labels:
        indices = np.flatnonzero(values.ravel() == label)
        if not indices.size or label not in names:
            raise ValueError(f"Label {label} must exist in both the atlas and XML")
        regions.append(dict(label_id=label, name=names[label],
                            name_zh=CHINESE_NAMES.get(str(label), names[label]), indices=indices))
    return image, regions


def region_counts(array, indices, edges):
    values = array.ravel()[indices]
    finite = np.isfinite(values)
    retained = values[finite & (values != 0)]
    counts, _ = np.histogram(retained, edges)
    if counts.sum() != retained.size:
        raise ValueError("Histogram range does not cover all retained regional voxels")
    stats = dict(atlas_voxels=int(values.size), valid_voxels=int(retained.size),
                 excluded_zero_voxels=int(np.count_nonzero(values == 0)),
                 excluded_nonfinite_voxels=int(np.count_nonzero(~finite)),
                 min=float(retained.min()) if retained.size else "",
                 max=float(retained.max()) if retained.size else "",
                 mean=float(retained.mean()) if retained.size else "",
                 std_population=float(retained.std(ddof=0)) if retained.size else "",
                 median=float(np.median(retained)) if retained.size else "")
    return counts, stats


def render(summaries, regions, edges, output_dir, dpi, age_top_code=None):
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    groups = sorted({g for summary in summaries for g in summary})
    colors = {g: plt.get_cmap("tab10")(i % 10) for i, g in enumerate(groups)}
    visible = np.flatnonzero((edges[:-1] >= 0) & (edges[1:] <= 2 + 1e-12))
    if not visible.size:
        raise ValueError("No bins in the display range [0,2]")
    local_edges = edges[visible[0]:visible[-1]+2]
    peak = max((float(v["mean"][visible].max()) for summary in summaries for v in summary.values()), default=0)
    fig, axes = plt.subplots(1, len(regions), figsize=(6 * len(regions), 5.7),
                             sharex=True, sharey=True, squeeze=False)
    for ax, region, summary in zip(axes[0], regions, summaries):
        for group, values in sorted(summary.items()):
            ax.stairs(values["mean"][visible], local_edges, baseline=None,
                      color=colors[group], linewidth=1.7,
                      label=f"{jhu_age_group_label(group, age_top_code)} 歲（n={values['n']}）")
        ax.set(title=f"標籤 {region['label_id']}：{region['name_zh']}",
               xlabel="Voxel 關係數值", xlim=(0, 2))
        ax.set_ylim(0, max(1, peak * 1.1))
        ax.xaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", alpha=0.23)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if summary:
            ax.legend(title="年齡組", frameon=False, fontsize=9, loc="upper right")
        else:
            ax.text(0.5, 0.5, "此區域無可供年齡分析的資料", transform=ax.transAxes, ha="center")
    axes[0, 0].set_ylabel("每位受試者平均 voxel 數")
    fig.suptitle("JHU 白質區域：各年齡組平均分佈", fontsize=17, y=0.99)
    age_note = "年齡每 10 歲分組" if age_top_code is None else f"年齡每 10 歲分組，{age_top_code}+ 合併"
    fig.text(0.5, 0.025, age_note + "｜數值每 0.05 分箱｜排除零值與非有限值｜先算每人再平均｜不平滑",
             ha="center", fontsize=10, color="#555555")
    fig.tight_layout(rect=(0, 0.055, 1, 0.95))
    fig.savefig(output_dir / "jhu_labels_age_group_mean_histograms.jpg", dpi=dpi)
    plt.close(fig)


def read_histograms(data_dir, age_csv, atlas_path, xml_path, labels):
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("Label IDs must be unique and nonempty")
    atlas, regions = read_atlas(atlas_path, xml_path, labels)
    files = sorted(p for p in data_dir.iterdir() if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz")))
    if not files:
        raise ValueError("No NIfTI images found")
    edges = common_bin_edges(files)
    ages = load_ages(age_csv, [])
    subject_ages = np.full(len(files), np.nan)
    counts = np.zeros((len(files), len(regions), len(edges) - 1), dtype=np.uint32)
    for index, path in enumerate(files):
        image = nib.load(path)
        if image.shape != atlas.shape or not np.allclose(image.affine, atlas.affine, atol=1e-5, rtol=0):
            raise ValueError(f"Atlas and subject grids differ: {path.name}")
        match = re.search(r"sub-(ACN\d+)", path.name)
        subject_id = match.group(1) if match else path.stem
        subject_ages[index] = ages.get(subject_id, np.nan)
        values = image.get_fdata().ravel()
        for region_index, region in enumerate(regions):
            retained = values[region["indices"]]
            retained = retained[np.isfinite(retained) & (retained != 0)]
            counts[index, region_index], _ = np.histogram(retained, edges)
        if index == 0 or (index + 1) % 100 == 0 or index + 1 == len(files):
            print(f"JHU labels: {index + 1}/{len(files)}", flush=True)
    return regions, subject_ages, counts, edges


def summarize_groups(counts, ages, age_top_code):
    jhu_age_group_start(0, age_top_code)
    summaries = []
    for region in counts.transpose(1, 0, 2):
        groups = {}
        for index, age in enumerate(ages):
            if np.isfinite(age) and region[index].sum():
                groups.setdefault(jhu_age_group_start(age, age_top_code), []).append(index)
        summaries.append(group_summary(region, groups))
    return summaries


def run(data_dir, age_csv, atlas_path, xml_path, output_dir, labels=(3, 4, 5), dpi=160, age_top_code=None):
    regions, ages, counts, edges = read_histograms(data_dir, age_csv, atlas_path, xml_path, labels)
    summaries = summarize_groups(counts, ages, age_top_code)
    if not any(summaries):
        raise ValueError("No subjects with valid regional voxels and ages")
    output_dir.mkdir(parents=True, exist_ok=True)
    render(summaries, regions, edges, output_dir, dpi, age_top_code)
    return summaries, edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR.parent / "masked_wm_data_combined_mask")
    parser.add_argument("--age-csv", type=Path, default=PROJECT_DIR.parent / "paitient_age_only.csv")
    parser.add_argument("--atlas", type=Path, default=PROJECT_DIR.parent / "JHU_ICMB_labels" / "JHU-ICBM-labels-2mm.nii.gz")
    parser.add_argument("--label-xml", type=Path, default=PROJECT_DIR.parent / "JHU_ICMB_labels" / "JHU-labels.xml")
    parser.add_argument("--labels", nargs="+", type=int, default=[3, 4, 5])
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs" / "jhu_labels")
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--age-top-code", type=int, help="Combine ages at or above this decade, e.g. 80 becomes 80+")
    args = parser.parse_args()
    run(args.data_dir, args.age_csv, args.atlas, args.label_xml, args.output_dir, args.labels, args.dpi, args.age_top_code)


if __name__ == "__main__":
    main()
