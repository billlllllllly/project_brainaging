"""Per-original-voxel, four-age-group normality diagnostics (not age effects).

Missing = exact zero or nonfinite. No imputation, clipping or spatial smoothing.
QQ RMSE uses 100 midpoint probabilities after within-cell sample-SD scaling.
Normal Monte Carlo references are matched to the exact valid sample size.
Shapiro p values receive one BH correction across all voxel x group tests.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from voxel_age_association import read_subjects
from voxel_depth_age_significance import AGE_LABELS, corrected_scores
from voxel_histograms import PROJECT_DIR


def probability_grid(points=100):
    if points < 10:
        raise ValueError("Use at least 10 interior quantile points")
    return (np.arange(points, dtype=float)+.5)/points


def group_diagnostics(values, probabilities):
    """Subjects x voxels -> diagnostics; constant and n<3 cells are untestable."""
    y = np.asarray(values, dtype=float)
    if y.ndim != 2:
        raise ValueError("Expected subject x voxel matrix")
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 1 or not np.all((probabilities > 0) & (probabilities < 1)):
        raise ValueError("Use interior quantile probabilities")
    valid = np.isfinite(y) & (y != 0)
    n = valid.sum(axis=0)
    columns = y.shape[1]
    result = dict(n=n, status=np.full(columns, "insufficient_n", dtype="U24"))
    for key in ("mean", "sample_sd", "qq_rmse", "shapiro_w", "shapiro_p"):
        result[key] = np.full(columns, np.nan)
    result["qq_z"] = np.full((columns, len(probabilities)), np.nan)
    result["qq_raw"] = np.full((columns, len(probabilities)), np.nan)
    normal = stats.norm.ppf(probabilities)
    for count in np.unique(n[n >= 3]):
        ix = np.flatnonzero(n == count)
        ordered = np.sort(np.where(valid[:, ix], y[:, ix], np.nan), axis=0)[:count]
        means, sd = ordered.mean(axis=0), ordered.std(axis=0, ddof=1)
        result["mean"][ix], result["sample_sd"][ix] = means, sd
        varying = (ordered[-1] > ordered[0]) & np.isfinite(sd) & (sd > 0)
        result["status"][ix] = "constant"
        use = ix[varying]
        if not len(use):
            continue
        sample = ordered[:, varying]
        raw_q = np.quantile(sample, probabilities, axis=0, method="linear").T
        z_q = (raw_q-means[varying, None])/sd[varying, None]
        test = stats.shapiro(sample, axis=0)
        result["qq_raw"][use], result["qq_z"][use] = raw_q, z_q
        result["qq_rmse"][use] = np.sqrt(np.mean((z_q-normal)**2, axis=1))
        result["shapiro_w"][use], result["shapiro_p"][use] = test.statistic, test.pvalue
        result["status"][use] = "ok"
    return result


def simulate_reference(n, probabilities, simulations=10000, seed=20261110):
    """IID Gaussian null with mean/SD re-estimated in EVERY replicate.

    Seed depends only on base seed and n; the cache is independent of processing
    order. Bands are pointwise 95%, not simultaneous QQ confidence envelopes.
    """
    if n < 3 or simulations < 100:
        raise ValueError("Reference needs n>=3 and at least 100 simulations")
    probabilities = np.asarray(probabilities, dtype=float)
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(n)]))
    z_quantiles = np.empty((simulations, len(probabilities)))
    normal = stats.norm.ppf(probabilities)
    for start in range(0, simulations, 500):
        stop = min(start+500, simulations)
        samples = rng.standard_normal((stop-start, int(n)))
        z = (samples-samples.mean(axis=1, keepdims=True))/samples.std(axis=1, ddof=1, keepdims=True)
        z_quantiles[start:stop] = np.quantile(z, probabilities, axis=1, method="linear").T
    distances = np.sqrt(np.mean((z_quantiles-normal)**2, axis=1))
    bounds = np.quantile(distances, [.025, .5, .95, .975], method="linear")
    return dict(n=int(n), simulations=int(simulations), seed=int(seed),
                rmse_low025=float(bounds[0]), rmse_median=float(bounds[1]),
                rmse_upper95=float(bounds[2]), rmse_upper975=float(bounds[3]),
                sorted_rmse=np.sort(distances),
                qq_pointwise_low025=np.quantile(z_quantiles, .025, axis=0),
                qq_pointwise_high975=np.quantile(z_quantiles, .975, axis=0))


def calibrate(result, references):
    for key in ("rmse_null_low025", "rmse_null_median", "rmse_null_upper95",
                "rmse_null_upper975", "rmse_over_null95", "rmse_null_percentile"):
        result[key] = np.full(len(result["n"]), np.nan)
    for n, ref in references.items():
        ix = (result["n"] == n) & (result["status"] == "ok")
        for suffix in ("low025", "median", "upper95", "upper975"):
            result["rmse_null_"+suffix][ix] = ref["rmse_"+suffix]
        observed = result["qq_rmse"][ix]
        result["rmse_over_null95"][ix] = observed/ref["rmse_upper95"]
        result["rmse_null_percentile"][ix] = 100*np.searchsorted(ref["sorted_rmse"], observed, side="right")/ref["simulations"]
    return result


def correct_family(results):
    p = np.stack([result["shapiro_p"] for result in results])
    q, score = corrected_scores(p.ravel())
    for g, result in enumerate(results):
        result["shapiro_q"] = q.reshape(p.shape)[g]
        result["shapiro_q_score"] = score.reshape(p.shape)[g]
    return int(np.isfinite(p).sum())


def run(data_dir, age_csv, atlas_path, xml_path, output_dir, simulations=10000, seed=20261110, points=100):
    from voxel_normality_report import render
    probabilities = probability_grid(points)
    _, regions, ids, _, subjects, values = read_subjects(data_dir, age_csv, atlas_path, xml_path, list(range(1, 51)))
    arrays = dict(label_ids=ids, ages=np.array([subject["age_years"] for subject in subjects]))
    results, cohort_n = [], []
    for g, start in enumerate((50, 60, 70, 80)):
        mask = (arrays["ages"] >= start) & ((arrays["ages"] < start+10) if start < 80 else True)
        cohort_n.append(int(mask.sum()))
        result = group_diagnostics(values[mask], probabilities)
        results.append(result)
        print(f"Calculated normality {AGE_LABELS[g]}: {np.sum(result['status']=='ok')} voxels", flush=True)
    # Retain no raw subject matrix in the report; the original sources remain untouched.
    sample_sizes = sorted({int(n) for result in results for n in result["n"][result["status"] == "ok"]})
    references = {}
    for n in sample_sizes:
        references[n] = simulate_reference(n, probabilities, simulations, seed)
        print(f"Gaussian reference n={n}: {simulations} replicates", flush=True)
    for result in results:
        calibrate(result, references)
    family_n = correct_family(results)
    # Independent single-column oracle checks across every label and group.
    checked = 0
    for label in np.unique(ids):
        for g, start in enumerate((50, 60, 70, 80)):
            candidates = np.flatnonzero((ids == label) & (results[g]["status"] == "ok"))
            if not len(candidates):
                continue
            i = candidates[len(candidates)//2]
            mask = (arrays["ages"] >= start) & ((arrays["ages"] < start+10) if start < 80 else True)
            y = values[mask, i]
            y = y[np.isfinite(y) & (y != 0)]
            z = (y-y.mean())/y.std(ddof=1)
            oracle = np.sqrt(np.mean((np.quantile(z, probabilities, method="linear")-stats.norm.ppf(probabilities))**2))
            np.testing.assert_allclose(results[g]["qq_rmse"][i], oracle, rtol=1e-12, atol=1e-13)
            test = stats.shapiro(y)
            np.testing.assert_allclose(results[g]["shapiro_w"][i], test.statistic, rtol=1e-12)
            np.testing.assert_allclose(results[g]["shapiro_p"][i], test.pvalue, rtol=1e-9, atol=1e-15)
            checked += 1
    metadata = dict(subjects=len(subjects), atlas_voxels=len(ids), age_groups=list(AGE_LABELS), cohort_n=cohort_n,
                    age_range=[float(arrays["ages"].min()), float(arrays["ages"].max())],
                    valid_tests=family_n, shapiro_fdr_family="one joint family over all 50 JHU labels x four age groups",
                    shapiro_q_lt_005=[int(np.sum(r["shapiro_q"] < .05)) for r in results],
                    rmse_above_null95=[int(np.sum(r["rmse_over_null95"] > 1)) for r in results],
                    valid_by_group=[int(np.sum(r["status"] == "ok")) for r in results],
                    simulations=simulations, seed=seed, reference_sample_sizes=sample_sizes, quantile_points=points,
                    quantile_probabilities="(k-0.5)/K, k=1..K", quantile_method="numpy linear",
                    scaling="per voxel AND age group; observed mean and sample SD ddof=1",
                    null_model="IID N(0,1); re-estimate mean/SD every replicate; exact valid sample size",
                    missing_policy="omit exact zeros and nonfinite; no imputation",
                    constant_policy="constant or n<3 -> untestable; never mark as normal",
                    null95_interpretation="one-sided 95th percentile of null RMSE, unadjusted diagnostic reference; NOT FDR significance",
                    envelope_interpretation="pointwise 95% under fitted standardized Gaussian, not simultaneous band",
                    rmse_null_percentile_interpretation="empirical reference percentile, NOT a p/q value or probability of normality",
                    raw_values_smoothed=False, values_clipped=False,
                    input_data_dir=str(data_dir.resolve()), age_csv=str(age_csv.resolve()), atlas_path=str(atlas_path.resolve()))
    output_dir.mkdir(parents=True, exist_ok=True)
    names = {str(r["label_id"]): r["name_zh"] for r in regions}
    render(output_dir, arrays, results, names)
    for result in results:
        np.testing.assert_allclose(result["qq_raw"],
                                   result["qq_z"] * result["sample_sd"][:, None] + result["mean"][:, None],
                                   equal_nan=True)
    metadata["single_voxel_group_oracles_checked"] = checked
    print(json.dumps(metadata, ensure_ascii=True, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR.parent/"masked_wm_data_combined_mask")
    parser.add_argument("--age-csv", type=Path, default=PROJECT_DIR.parent/"paitient_age_only.csv")
    parser.add_argument("--atlas", type=Path, default=PROJECT_DIR.parent/"JHU_ICMB_labels"/"JHU-ICBM-labels-2mm.nii.gz")
    parser.add_argument("--label-xml", type=Path, default=PROJECT_DIR.parent/"JHU_ICMB_labels"/"JHU-labels.xml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR/"outputs"/"voxel_normality")
    parser.add_argument("--simulations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--quantile-points", type=int, default=100)
    args = parser.parse_args()
    run(args.data_dir, args.age_csv, args.atlas, args.label_xml, args.output_dir, args.simulations, args.seed, args.quantile_points)


if __name__ == "__main__":
    main()
