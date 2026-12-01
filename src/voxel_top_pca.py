"""Subject-level PCA of the top-ranked 20% original white-matter voxels.

Selection uses whole-atlas age significance (default: four-group Welch).
PCA inputs are individual consistency values, not p/q/depth or group means.
Age groups 50-59, 60-69, 70+ are annotations only during the PCA fit.
The complete selection+PCA pipeline is age-informed, exploratory, in-sample.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import linalg, stats

from voxel_age_association import association_statistics, read_subjects
from voxel_depth_age_significance import corrected_scores, welch_by_label
from voxel_histograms import PROJECT_DIR


GROUPS = ("50-59", "60-69", "70+")
COLORS = ("#0072b2", "#d55e00", "#009e73")


def age_groups(ages):
    ages = np.asarray(ages, dtype=float)
    if not np.isfinite(ages).all() or np.any(ages < 50):
        raise ValueError("Expected finite ages >=50")
    return np.where(ages < 60, GROUPS[0], np.where(ages < 70, GROUPS[1], GROUPS[2]))


def select_top(q, p, fraction=.2):
    """Exact ceil(fraction*eligible) count; ties break by raw p, then source row."""
    q, p = np.asarray(q, dtype=float), np.asarray(p, dtype=float)
    if q.ndim != 1 or p.shape != q.shape or not 0 < fraction <= 1:
        raise ValueError("Expected matching 1D p/q and fraction in (0,1]")
    valid = np.isfinite(q) & np.isfinite(p)
    if np.any(valid & ((q < 0) | (q > 1) | (p < 0) | (p > 1))):
        raise ValueError("Invalid probability")
    indices = np.flatnonzero(valid)
    if not len(indices):
        raise ValueError("No eligible voxel statistics")
    order = np.lexsort((indices, p[indices], q[indices]))
    ordered = indices[order]
    count = int(np.ceil(fraction*len(indices)))
    selected = ordered[:count]
    cutoff = float(q[selected[-1]])
    return selected, dict(eligible_voxels=len(indices), selected_voxels=count, fraction_requested=fraction,
                          fraction_actual=count/len(indices), cutoff_q=cutoff,
                          selected_q_lt_005=int(np.sum(q[selected] < .05)),
                          cutoff_q_total_ties=int(np.sum(q[indices] == cutoff)),
                          cutoff_q_selected_ties=int(np.sum(q[selected] == cutoff)),
                          tie_rule="q ascending, then p ascending, then original source voxel row",
                          rounding="ceil(fraction * all finite p/q voxels); no extra q<0.05 filter")


def fit_pca(raw_values, components=10):
    """Mean-impute per feature; sample-SD z scale; exact centered economy SVD.

    Zero/nonfinite are missing, never an observed zero consistency. Mean and
    sample SD are estimated across the full descriptive cohort. Entirely
    missing/constant columns are recorded and excluded, without replenishment.
    """
    values = np.asarray(raw_values, dtype=float)
    if values.ndim != 2 or values.shape[0] < 3 or not values.shape[1] or components < 1:
        raise ValueError("Expected >=3 subjects, >=1 features, positive component count")
    valid = np.isfinite(values) & (values != 0)
    count = valid.sum(0)
    mean = np.divide(np.where(valid, values, 0).sum(0), count,
                     out=np.zeros(values.shape[1]), where=count > 0)
    filled = np.where(valid, values, mean)
    sd = np.std(filled, axis=0, ddof=1)
    minimum=np.min(np.where(valid,values,np.inf),axis=0)
    maximum=np.max(np.where(valid,values,-np.inf),axis=0)
    keep = (count >= 2) & (maximum > minimum) & np.isfinite(sd) & (sd > 0)
    if not keep.any():
        raise ValueError("No varying usable features after imputation")
    z = (filled[:, keep]-mean[keep])/sd[keep]
    center = z.mean(0)
    z = z-center
    u, singular, vt = linalg.svd(z, full_matrices=False, lapack_driver="gesdd")
    tolerance = np.finfo(float).eps*max(z.shape)*singular[0]
    rank = int(np.sum(singular > tolerance))
    if rank < 1:
        raise ValueError("PCA matrix has zero numerical rank")
    retained = min(components, rank)
    weights = vt[:retained].copy()
    scores = u[:, :retained]*singular[:retained]
    # A sign convention for reproducible plots; axis direction is not intrinsic.
    pivots = np.argmax(np.abs(weights), axis=1)
    signs = np.where(weights[np.arange(retained), pivots] < 0, -1., 1.)
    weights *= signs[:, None]
    scores *= signs[None, :]
    variance = singular**2/(len(values)-1)
    ratio = variance/variance.sum()
    cumulative = np.cumsum(ratio)
    reconstruction = scores@weights
    residual_fraction = float(np.sum((z-reconstruction)**2)/np.sum(z*z))
    np.testing.assert_allclose(weights@weights.T, np.eye(retained), atol=1e-10)
    np.testing.assert_allclose(z@weights.T, scores, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(np.var(scores, axis=0, ddof=1), variance[:retained], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(residual_fraction, 1-ratio[:retained].sum(), atol=1e-10)
    return dict(scores=scores, weights=weights, feature_correlations=weights*np.sqrt(variance[:retained,None]),
                singular_values=singular, explained_variance=variance, explained_variance_ratio=ratio,
                cumulative_variance_ratio=cumulative, feature_keep=keep,
                feature_mean=mean, feature_sd=sd, standardized_center=center,
                feature_valid_n=count, feature_missing_n=len(values)-count,
                subject_missing_n=(~valid[:,keep]).sum(1), numerical_rank=rank,
                retained_components=retained, reconstruction_residual_fraction=residual_fraction,
                components_for_50=int(np.searchsorted(cumulative,.5)+1),
                components_for_80=int(np.searchsorted(cumulative,.8)+1),
                components_for_90=int(np.searchsorted(cumulative,.9)+1),
                components_for_95=int(np.searchsorted(cumulative,.95)+1))


def three_group_welch(values, ages):
    groups = age_groups(ages)
    columns = values.shape[1]
    p = np.full(columns,np.nan)
    for start in range(0,columns,256):
        y = values[:,start:start+256]
        parts=[np.where(np.isfinite(y[groups==g]) & (y[groups==g] != 0),y[groups==g],np.nan) for g in GROUPS]
        regular=np.ones(y.shape[1],dtype=bool)
        for part in parts:
            valid=np.isfinite(part);n=valid.sum(0)
            minimum=np.min(np.where(valid,part,np.inf),axis=0) if len(part) else np.full(y.shape[1],np.inf)
            maximum=np.max(np.where(valid,part,-np.inf),axis=0) if len(part) else np.full(y.shape[1],-np.inf)
            regular &= (n>=2)&(maximum>minimum)
        if regular.any():
            result=stats.f_oneway(*[part[:,regular] for part in parts],axis=0,equal_var=False,nan_policy="omit")
            local=np.flatnonzero(regular)+start;p[local]=result.pvalue
    q,_=corrected_scores(p)
    return p,q


def rank_voxels(method, raw, ages, label_ids):
    if method == "welch3":
        p, q = three_group_welch(raw, ages)
        description = "three-group Welch ANOVA"
    elif method == "welch4":
        arrays = welch_by_label(raw, ages, label_ids)
        p, q = arrays["p"], arrays["q"]
        description = "four-group Welch ANOVA"
    elif method == "regression":
        arrays = association_statistics(raw, ages)
        p, q = arrays["regression_p"], arrays["regression_q"]
        description = "continuous-age OLS slope HC3"
    else:
        raise ValueError(f"Unknown selection method: {method}")
    return p, q, {"selection_method": description + ", whole-atlas BH q"}


def run(data_dir,age_csv,atlas_path,xml_path,output_dir,method="welch4",fraction=.2,components=10,dpi=160):
    from voxel_top_pca_report import render
    _, _, ids, _, subjects, raw = read_subjects(data_dir, age_csv, atlas_path, xml_path, list(range(1, 51)))
    ages = np.array([subject["age_years"] for subject in subjects])
    p, q, selection = rank_voxels(method, raw, ages, ids)
    selected,details=select_top(q,p,fraction)
    selected_raw=raw[:,selected].copy();del raw
    result=fit_pca(selected_raw,components)
    keep = result["feature_keep"]
    groups=age_groups(ages)
    metadata=dict(subjects=len(subjects),age_range=[float(ages.min()),float(ages.max())],
                  group_n={g:int(np.sum(groups==g)) for g in GROUPS},groups=list(GROUPS),
                  selection={**selection,**details},scope="one PCA combining all JHU labels 1-50",
                  matrix_shape=[len(subjects),int(keep.sum())],dropped_selected_features=int((~keep).sum()),
                  retained_components=result["retained_components"],numerical_rank=result["numerical_rank"],
                  missing_entries_selected=int(result["feature_missing_n"].sum()),
                  missing_entries_used=int(result["feature_missing_n"][keep].sum()),
                  subjects_with_imputation=int(np.sum(result["subject_missing_n"]>0)),
                  missing_policy="exact zero/nonfinite => mean imputation per voxel, pooled across cohort without age groups",
                  scaling="per-voxel z score; sample SD ddof=1 after mean imputation, then exact residual centering",
                  pca="exact economy SVD, no whitening; no age/group columns in PCA matrix",
                  sign_convention="largest absolute eigenvector weight positive per component",
                  variance_targets={str(v):result[f"components_for_{v}"] for v in (50,80,90,95)},
                  explained_variance_ratio_first10=result["explained_variance_ratio"][:10].tolist(),
                  raw_values_smoothed=False,values_clipped=False,covariates_adjusted=False,
                  interpretation="age-informed feature selection and PCA on the same cohort; descriptive exploration only, not independent age classification validation",
                  input_data_dir=str(data_dir.resolve()),age_csv=str(age_csv.resolve()),atlas_path=str(atlas_path.resolve()))
    output_dir.mkdir(parents=True,exist_ok=True)
    render(output_dir, result, ages, fraction, dpi)
    print(json.dumps({"shape":metadata["matrix_shape"],"groups":metadata["group_n"],"first3":metadata["explained_variance_ratio_first10"][:3]}),flush=True)
    return result,metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=PROJECT_DIR.parent/"masked_wm_data_combined_mask")
    parser.add_argument("--age-csv",type=Path,default=PROJECT_DIR.parent/"paitient_age_only.csv")
    parser.add_argument("--atlas",type=Path,default=PROJECT_DIR.parent/"JHU_ICMB_labels"/"JHU-ICBM-labels-2mm.nii.gz")
    parser.add_argument("--label-xml",type=Path,default=PROJECT_DIR.parent/"JHU_ICMB_labels"/"JHU-labels.xml")
    parser.add_argument("--output-dir",type=Path,default=PROJECT_DIR/"outputs"/"voxel_top20_pca")
    parser.add_argument("--selection",choices=("welch4","regression","welch3"),default="welch4")
    parser.add_argument("--fraction",type=float,default=.2)
    parser.add_argument("--components",type=int,default=10)
    parser.add_argument("--dpi",type=int,default=160)
    args=parser.parse_args()
    run(args.data_dir,args.age_csv,args.atlas,args.label_xml,args.output_dir,args.selection,args.fraction,args.components,args.dpi)


if __name__=="__main__":
    main()
