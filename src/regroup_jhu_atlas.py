"""Draw all JHU histogram groups from the original scans with ages 80+ merged."""
import argparse
import json
from pathlib import Path

from jhu_label_histograms import read_histograms, render, summarize_groups
from voxel_histograms import PROJECT_DIR


def run(data_dir, age_csv, atlas_path, xml_path, output_dir, dpi=160):
    groups = json.loads(Path(__file__).with_name("groups.json").read_text(encoding="utf-8"))
    label_ids = [label for group in groups for label in group["labels"]]
    regions, ages, counts, edges = read_histograms(data_dir, age_csv, atlas_path, xml_path, label_ids)
    summaries = summarize_groups(counts, ages, age_top_code=80)
    if not any(summaries):
        raise ValueError("No subjects with valid regional voxels and ages")
    indices = {label: index for index, label in enumerate(label_ids)}
    for group in groups:
        selected = [indices[label] for label in group["labels"]]
        folder = output_dir / group["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        render([summaries[i] for i in selected], [regions[i] for i in selected], edges, folder, dpi, age_top_code=80)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR.parent / "masked_wm_data_combined_mask")
    parser.add_argument("--age-csv", type=Path, default=PROJECT_DIR.parent / "paitient_age_only.csv")
    parser.add_argument("--atlas", type=Path, default=PROJECT_DIR.parent / "JHU_ICMB_labels" / "JHU-ICBM-labels-2mm.nii.gz")
    parser.add_argument("--label-xml", type=Path, default=PROJECT_DIR.parent / "JHU_ICMB_labels" / "JHU-labels.xml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs" / "jhu_whole_atlas")
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()
    run(args.data_dir, args.age_csv, args.atlas, args.label_xml, args.output_dir, args.dpi)


if __name__ == "__main__":
    main()
