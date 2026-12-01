"""Original-voxel age OLS/HC3, Pearson r and Spearman rho across JHU labels.

Subjects are independent rows; exact zeros/nonfinite observations are omitted
per voxel. Regression and Spearman receive separate whole-atlas BH families.
"""
import argparse
import re
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import stats

from MRI_loader import MRIDATA
from jhu_label_histograms import read_atlas
from voxel_histograms import PROJECT_DIR, load_ages
from voxel_depth_age_significance import corrected_scores


def moments(x, y, valid):
    n = valid.sum(0)
    safe_n = np.maximum(n, 1)
    mx, my = np.where(valid, x, 0).sum(0)/safe_n, np.where(valid, y, 0).sum(0)/safe_n
    dx, dy = np.where(valid, x-mx, 0), np.where(valid, y-my, 0)
    xx, yy, xy = (dx*dx).sum(0), (dy*dy).sum(0), (dx*dy).sum(0)
    return n, mx, my, dx, dy, xx, yy, xy


def association_voxels(values, ages):
    """OLS y=intercept65+slope_decade*(age-65)/10; HC3 t(n-2).

    HC3 slope variance=sum((dx/Sxx * residual/(1-h))**2), where
    h=1/n+dx**2/Sxx. Pearson is descriptive; its classical p is not
    used to select discoveries. Spearman uses average tied ranks and
    SciPy's large-sample t approximation, separately FDR corrected.
    """
    y, ages = np.asarray(values, dtype=float), np.asarray(ages, dtype=float)
    if y.ndim != 2 or ages.shape != (len(y),) or not len(y):
        raise ValueError("Expected nonempty subject x voxel values and one age per subject")
    x = np.broadcast_to(((ages-65)/10)[:, None], y.shape)
    valid = np.isfinite(y) & (y != 0) & np.isfinite(x)
    n, mx, my, dx, dy, xx, yy, xy = moments(x, y, valid)
    amin = np.min(np.where(valid, ages[:, None], np.inf), axis=0)
    amax = np.max(np.where(valid, ages[:, None], -np.inf), axis=0)
    ymin = np.min(np.where(valid, y, np.inf), axis=0)
    ymax = np.max(np.where(valid, y, -np.inf), axis=0)
    variable_x, variable_y = (amax > amin), (ymax > ymin)
    base = (n >= 3) & variable_x & variable_y & (xx > 0) & (yy > 0)
    status = np.full(y.shape[1], "insufficient_n", dtype="U32")
    status[(n >= 3) & ~variable_x] = "constant_age"
    status[(n >= 3) & variable_x & ~variable_y] = "constant_consistency"
    status[base] = "ok"
    slope = np.divide(xy, xx, out=np.full_like(xx, np.nan), where=base)
    intercept = my-slope*mx
    r = np.divide(xy, np.sqrt(xx*yy), out=np.full_like(xx, np.nan), where=base)
    r = np.clip(r, -1, 1)
    residual = np.where(valid, dy-slope*dx, 0)
    h = 1/np.maximum(n, 1)+dx*dx/np.where(xx > 0, xx, 1)
    high_leverage = np.any(valid & (h >= 1-1e-12), axis=0)
    denom = np.where(valid & (h < 1-1e-12), 1-h, 1)
    hc3_variance = np.sum((dx/np.where(xx > 0, xx, 1)*residual/denom)**2, axis=0)
    sse = np.sum(residual**2, axis=0)
    zero_residual = base & (sse <= 64*np.finfo(float).eps*yy)
    regular = base & ~high_leverage & ~zero_residual & np.isfinite(hc3_variance) & (hc3_variance > 0)
    regression_status = status.copy()
    regression_status[base & high_leverage] = "unit_leverage"
    regression_status[zero_residual & ~high_leverage] = "zero_residual_variance"
    regression_status[base & ~high_leverage & ~zero_residual & ~regular] = "invalid_hc3_variance"
    se = np.where(regular, np.sqrt(hc3_variance), np.nan)
    tvalue = np.divide(slope, se, out=np.full_like(xx, np.nan), where=regular)
    p = np.full_like(xx, np.nan)
    p[regular] = 2*stats.t.sf(np.abs(tvalue[regular]), n[regular]-2)
    critical = stats.t.ppf(.975, np.maximum(n-2, 1))
    rx = stats.rankdata(np.where(valid, x, np.nan), axis=0, method="average", nan_policy="omit")
    ry = stats.rankdata(np.where(valid, y, np.nan), axis=0, method="average", nan_policy="omit")
    _, _, _, _, _, rxx, ryy, rxy = moments(rx, ry, valid)
    rho = np.divide(rxy, np.sqrt(rxx*ryy), out=np.full_like(xx, np.nan), where=base)
    rho = np.clip(rho, -1, 1)
    spearman_p = np.full_like(xx, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        rank_t = rho[base]*np.sqrt((n[base]-2)/((1+rho[base])*(1-rho[base])))
    spearman_p[base] = 2*stats.t.sf(np.abs(rank_t), n[base]-2)
    return dict(n=n, age_min=np.where(n > 0, amin, np.nan), age_max=np.where(n > 0, amax, np.nan),
                slope_decade=slope, slope_year=slope/10, intercept_age65=intercept,
                pearson_r=r, r_squared=r*r, hc3_se_decade=se, hc3_t=tvalue,
                hc3_df=np.where(regular, n-2, np.nan),
                slope_ci95_low=slope-critical*se, slope_ci95_high=slope+critical*se,
                regression_p=p, regression_status=regression_status,
                spearman_rho=rho, spearman_p=spearman_p, spearman_status=status,
                spearman_small_n=(n > 0) & (n <= 500))


def read_subjects(data_dir, age_csv, atlas_path, xml_path, labels):
    if not labels or len(labels) != len(set(labels)) or any(label <= 0 for label in labels):
        raise ValueError("Choose unique positive label IDs")
    atlas, regions = read_atlas(atlas_path, xml_path, labels)
    atlas_data = np.asarray(atlas.dataobj)
    ijk = np.argwhere(np.isin(atlas_data, labels))
    ids = atlas_data[tuple(ijk.T)].astype(int)
    order = np.lexsort((ijk[:, 0], ijk[:, 1], ijk[:, 2], ids))
    ijk, ids = ijk[order], ids[order]
    if set(ids) != set(labels):
        raise ValueError("A requested label has no atlas voxels")
    issues = []
    age_lookup = load_ages(age_csv, issues)
    if issues:
        raise ValueError("Resolve invalid or duplicate age CSV entries")
    files = sorted(p for p in data_dir.iterdir() if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz")))
    if not files:
        raise ValueError("No subject NIfTI images")
    subjects, seen = [], set()
    values = np.empty((len(files), len(ids)), dtype=float)
    for i, path in enumerate(files):
        match = re.search(r"sub-(ACN\d+)", path.name)
        if not match or match.group(1) not in age_lookup:
            raise ValueError(f"Missing subject age: {path.name}")
        subject = match.group(1)
        if subject in seen:
            raise ValueError(f"Duplicate subject: {subject}")
        seen.add(subject)
        age = age_lookup[subject]
        if not np.isfinite(age) or age < 50:
            raise ValueError("Expected finite ages >= 50, consistent with the previous cohort")
        image = nib.load(path)
        if image.shape != atlas.shape or not np.allclose(image.affine, atlas.affine, atol=1e-5, rtol=0):
            raise ValueError(f"MRI and atlas grids differ: {path.name}")
        values[i] = MRIDATA(str(path)).mri_array[tuple(ijk.T)]
        subjects.append(dict(subject_id=subject, filename=path.name, age_years=age))
        if i == 0 or (i+1) % 100 == 0 or i+1 == len(files):
            print(f"Read individual MRI {i+1}/{len(files)}", flush=True)
    return atlas, regions, ids, ijk, subjects, values


def independent_validation(values, ages, arrays):
    """Matrix-inverse HC3 oracle plus SciPy linregress/spearmanr per sample."""
    selected = []
    for label in np.unique(arrays["label_ids"]):
        ix = np.flatnonzero((arrays["label_ids"] == label) & np.isfinite(arrays["regression_p"]))
        if len(ix):
            selected.extend(ix[[0,len(ix)//2,-1]])
    for i in selected:
        valid = np.isfinite(values[:,i]) & (values[:,i] != 0) & np.isfinite(ages)
        age, y = ages[valid], values[valid,i]
        x = np.column_stack([np.ones(len(age)), (age-65)/10])
        coeff = np.linalg.lstsq(x,y,rcond=None)[0]
        inverse = np.linalg.inv(x.T@x)
        residual = y-x@coeff
        h = np.sum((x@inverse)*x,axis=1)
        meat = x.T@(((residual/(1-h))**2)[:,None]*x)
        se = np.sqrt((inverse@meat@inverse)[1,1])
        p = 2*stats.t.sf(abs(coeff[1]/se),len(y)-2)
        ols, rank = stats.linregress(age,y), stats.spearmanr(age,y)
        np.testing.assert_allclose(arrays["slope_decade"][i],ols.slope*10,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(arrays["pearson_r"][i],ols.rvalue,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(arrays["hc3_se_decade"][i],se,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(arrays["regression_p"][i],p,rtol=1e-8,atol=1e-300)
        np.testing.assert_allclose(arrays["spearman_rho"][i],rank.statistic,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(arrays["spearman_p"][i],rank.pvalue,rtol=1e-8,atol=1e-300)
    for prefix in ("regression", "spearman"):
        p = arrays[prefix+"_p"]
        order = np.flatnonzero(np.isfinite(p))
        order = order[np.argsort(p[order])]
        q = np.minimum(1,np.minimum.accumulate((len(order)*p[order]/np.arange(1,len(order)+1))[::-1])[::-1])
        np.testing.assert_allclose(arrays[prefix+"_q"][order],q,rtol=1e-12,atol=1e-300)
    return dict(independently_verified_voxels=len(selected), both_BH_families_verified=True)


def association_statistics(values, ages):
    blocks = [association_voxels(values[:, start:start + 256], ages)
              for start in range(0, values.shape[1], 256)]
    arrays = {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}
    for prefix in ("regression", "spearman"):
        arrays[prefix + "_q"], arrays[prefix + "_score"] = corrected_scores(arrays[prefix + "_p"])
    return arrays


def run(data_dir, age_csv, atlas_path, xml_path, output_dir, labels=tuple(range(1, 51)), dpi=150):
    from voxel_age_association_report import render

    labels = list(labels)
    atlas, regions, ids, ijk, subjects, values = read_subjects(data_dir, age_csv, atlas_path, xml_path, labels)
    ages = np.array([subject["age_years"] for subject in subjects])
    arrays = association_statistics(values, ages)
    arrays.update(label_ids=ids, coordinates_ijk0=ijk, coordinates_mm=nib.affines.apply_affine(atlas.affine, ijk))
    independent_validation(values, ages, arrays)
    metadata = dict(labels=labels, names_zh={str(region["label_id"]): region["name_zh"] for region in regions},
                    subjects=len(subjects),
                    correction_family_sizes={method: int(np.isfinite(arrays[method + "_p"]).sum())
                                             for method in ("regression", "spearman")})
    render(output_dir, arrays, metadata, dpi)
    return arrays, metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=PROJECT_DIR.parent/"masked_wm_data_combined_mask")
    parser.add_argument("--age-csv",type=Path,default=PROJECT_DIR.parent/"paitient_age_only.csv")
    parser.add_argument("--atlas",type=Path,default=PROJECT_DIR.parent/"JHU_ICMB_labels"/"JHU-ICBM-labels-2mm.nii.gz")
    parser.add_argument("--label-xml",type=Path,default=PROJECT_DIR.parent/"JHU_ICMB_labels"/"JHU-labels.xml")
    parser.add_argument("--output-dir",type=Path,default=PROJECT_DIR/"outputs"/"voxel_age_association")
    parser.add_argument("--labels",type=int,nargs="+",default=list(range(1,51)))
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()
    run(args.data_dir, args.age_csv, args.atlas, args.label_xml, args.output_dir, args.labels, args.dpi)


if __name__=="__main__":
    main()
