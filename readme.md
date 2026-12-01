# MRI voxel plots

Start with the **[illustrated analysis guide](docs/README.md)** for figures, captions and interpretation. Regional examples use **JHU label 4 (body of corpus callosum)**; whole-brain analyses include representative overview and PCA figures.

Python scripts for plotting white-matter MRI voxel distributions and age analyses. The scripts save only JPEG result figures under `outputs/` by default. Existing PNG results are also kept locally in this folder. Generated results are excluded from Git.

## Project layout

| Folder | Contents | Tracked in Git |
| --- | --- | --- |
| `src/` | Analysis scripts, shared helpers and atlas configuration | Yes |
| `tests/` | Automated scientific and integration checks | Yes |
| `docs/` | Analysis methods and the [code guide](docs/code_guide.md) | Yes |
| `docs/figures/` | Selected result snapshots used by the illustrated documentation | Yes |
| `outputs/` | Generated plots and analysis results | No |

MRI images and subject metadata should remain outside the repository, as described below. See [Git workflow](docs/git_workflow.md) for the cleanup and future commits.

## Setup

```powershell
python -m pip install -r requirements.txt
```

The scripts expect the following inputs beside the repository folder. You can also pass their locations with `--data-dir`, `--age-csv`, `--atlas`, and `--label-xml` where supported.

- `masked_wm_data_combined_mask/` with one registered NIfTI image per subject.
- `paitient_age_only.csv` with `subject_id` and `label` (age in years), matched to IDs such as `ACN0001` in filenames.
- `JHU_ICMB_labels/` with `JHU-ICBM-labels-2mm.nii.gz` and `JHU-labels.xml` for atlas plots.

## Plot commands

Run these commands from the repository root. Each command reads the original inputs and can run on its own.

| Plot | Command | JPEG output under `outputs/` |
| --- | --- | --- |
| One MRI slice | `python src/file_reading.py path/to/image.nii.gz` | `mri_slice.jpg` |
| Whole-volume histograms and age-group variability | `python src/voxel_histograms.py` | `age_group_mean_histograms.jpg`, `age_group_mean_std_histograms.jpg`, `age_group_boxplots.jpg`, `histograms/*.jpg` |
| Tricubic interpolation comparison | `python src/tricubic.py --input path/to/image.nii.gz --output outputs/tricubic/comparison.jpg` | `tricubic/comparison.jpg` |
| JHU label depth slices | `python src/voxel_depth.py --labels 6 11` | `voxel_depth/label_6_depth.jpg`, `voxel_depth/label_11_depth.jpg` |
| Fixed 40 mm regions | `python src/regional_analysis.py` | `regions/*.jpg` |
| JHU histograms for selected labels | `python src/jhu_label_histograms.py --labels 3 4 5 --age-top-code 80` | `jhu_labels/jhu_labels_age_group_mean_histograms.jpg` |
| One JHU label's voxel heatmap | `python src/voxel_label_analysis.py --label 11` | `voxel_labels/label_11/voxel_age_heatmap.jpg` |
| Depth and age-group significance | `python src/voxel_depth_age_significance.py` | `voxel_depth_age_significance/plots/*.jpg` |
| 3D age-group significance | `python src/voxel_significance_3d.py --labels 3 4 5` | `voxel_significance_3d/plots/*.jpg` |
| Voxel association with age | `python src/voxel_age_association.py` | `voxel_age_association/overview.jpg` and `voxel_age_association/plots/*.jpg` |
| Normality by voxel and age group | `python src/voxel_normality.py` | `voxel_normality/normality_overview.jpg` and `voxel_normality/figures/*.jpg` |
| PCA of the top 20% of voxels by age-group significance | `python src/voxel_top_pca.py` | `voxel_top20_pca/pca_scores.jpg`, `voxel_top20_pca/explained_variance.jpg` |

The default PCA ranks voxels by four-group Welch significance across the atlas. Use `--selection regression` for continuous-age regression or `--selection welch3` for three-group Welch. The 3D significance script computes the full correction family even when `--labels` selects a subset of plots.

Run `python src/regroup_jhu_atlas.py` for all JHU histogram groups, or `python src/audit_jhu_age.py` for the callosal distribution and age plots.

For the requested first SVR experiment using full-cohort top-20% PCA scores,
run `python src/exploratory_pca_svr.py`. See the
[experiment settings and limitations](docs/exploratory_pca_svr.md).
Its evaluation is exploratory because selection and PCA include evaluation subjects.

Use `--help` to see each script's options. See [analysis methods](docs/). Existing age-group plots can be viewed locally under `outputs/`.

## Tests

After installing the requirements, run the existing suite from the repository root:

```powershell
python -m unittest discover -s tests -v
```
