# Code guide

For a guided review of the results, start with the [illustrated analysis guide](README.md). It links the whole-brain summaries and label 4 examples to the method notes below. Selected documentation snapshots are kept in `docs/figures/`; generated outputs remain under `outputs/`.

Run scripts from the repository root using `python src/<script>.py`. Source files remain together so existing imports, commands and paths keep working.

## Loading and shared calculations

| File in `src/` | Purpose |
| --- | --- |
| `MRI_loader.py` | NIfTI loading with MRIcron-style indexing |
| `file_reading.py` | Command for displaying a single MRI slice |
| `voxel_histograms.py` | Whole-volume histograms, age loading, bins and common paths |
| `age_variation.py` | Age-group summaries and variation plots |
| `tricubic.py` | Tricubic interpolation and comparison command |
| `voxel_depth.py` | Atlas-label depth calculations and slices |
| `voxel_spatial_blocks.py` | Shared spatial-block calculations |

## Regional and atlas analyses

| File in `src/` | Purpose |
| --- | --- |
| `regional_analysis.py` | Fixed-size spatial-region analyses |
| `jhu_label_histograms.py` | Histograms for selected JHU labels |
| `regroup_jhu_atlas.py` | Run histogram analyses for configured atlas groups |
| `run_groups.ps1` | PowerShell entry point for `regroup_jhu_atlas.py` |
| `groups.json` | Atlas group configuration |
| `label_names_zh.json` | Chinese atlas-label display names |
| `audit_jhu_age.py` | Distribution and age audit plots |
| `voxel_label_analysis.py` | Per-label voxel heatmaps |

## Statistical analyses and figure helpers

| Analysis command in `src/` | Figure helper | Method notes |
| --- | --- | --- |
| `voxel_age_association.py` | `voxel_age_association_report.py` | [Age association](voxel_age_association.md) |
| `voxel_depth_age_significance.py` | Included in command | [Depth significance](voxel_depth_age_significance.md) |
| `voxel_significance_3d.py` | Included in command | [3D significance](voxel_significance_3d.md) |
| `voxel_normality.py` | `voxel_normality_report.py` | [Normality](voxel_normality.md) |
| `voxel_top_pca.py` | `voxel_top_pca_report.py` | [PCA](voxel_top_pca.md) |
| `label_pca_svr.py` | Included in command | [Per-label training-only PCA 50% + SVR](label_pca_svr.md) |
| `label_combination_pca_svr.py` | Included in command | [Cumulative top-2 through top-11 regional PCA-score concatenation + SVR](label_combination_pca_svr.md) |

The `*_report.py` modules are plotting helpers imported by the analysis commands. Their names do not indicate obsolete copies. Tests are grouped by their corresponding analysis in `tests/test_*.py`.
