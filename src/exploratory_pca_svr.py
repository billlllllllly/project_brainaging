"""One exploratory SVR experiment using the original full-cohort top-20% PCA.

Selection and PCA deliberately see the entire cohort, as requested. Evaluation
is held out ONLY from SVR fitting; its metrics are NOT independent validation.
"""
import argparse
import csv
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from voxel_age_association import read_subjects
from voxel_histograms import PROJECT_DIR
from voxel_top_pca import fit_pca, rank_voxels, select_top


LIMITATION = (
    "Exploratory only: voxel selection, imputation, voxel scaling and PCA use "
    "all subjects, including evaluation subjects and their ages for selection. "
    "The evaluation split is held out only from score scaling and SVR fitting. "
    "Errors may be optimistic and are not independent validation."
)


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(actual, predicted):
    return dict(mae_years=float(mean_absolute_error(actual, predicted)),
                rmse_years=float(np.sqrt(mean_squared_error(actual, predicted))),
                r2=float(r2_score(actual, predicted)) if len(actual) >= 2 else None,
                mean_error_years=float(np.mean(predicted - actual)))


def run(args):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    root = PROJECT_DIR.parent
    print("Reconstructing original full-cohort Welch4 top-20% PCA.", flush=True)
    _, _, labels, coordinates, subjects, raw = read_subjects(
        root / "masked_wm_data_combined_mask", root / "paitient_age_only.csv",
        root / "JHU_ICMB_labels/JHU-ICBM-labels-2mm.nii.gz",
        root / "JHU_ICMB_labels/JHU-labels.xml", list(range(1, 51)))
    ages = np.array([s["age_years"] for s in subjects])
    p, q, selection_method = rank_voxels("welch4", raw, ages, labels)
    selected, selection = select_top(q, p, .2)
    selected_raw = raw[:, selected].copy()
    del raw
    print(f"Selected {len(selected)} voxels; fitting original exact SVD.", flush=True)
    with threadpool_limits(limits=4):
        pca = fit_pca(selected_raw, components=3)
    del selected_raw
    scores = pca["scores"]
    if scores.shape != (len(ages), 3):
        raise ValueError("Expected three usable PCA components")
    assert np.isfinite(scores).all()
    assert len({s["subject_id"] for s in subjects}) == len(ages)
    print("PCA first-three explained variance:",
          pca["explained_variance_ratio"][:3].tolist(), flush=True)

    # Retain numerical results: the previous run saved figures only.
    keep = pca["feature_keep"]
    np.savez_compressed(
        out / "full_cohort_pca.npz", scores=scores, ages=ages,
        subject_ids=np.array([s["subject_id"] for s in subjects]),
        selected_source_indices=selected, feature_keep=keep,
        selected_coordinates=coordinates[selected], selected_labels=labels[selected],
        selected_p=p[selected], selected_q=q[selected],
        voxel_mean=pca["feature_mean"], voxel_sd=pca["feature_sd"],
        standardized_center=pca["standardized_center"], weights=pca["weights"],
        explained_variance_ratio=pca["explained_variance_ratio"])
    write_rows(out / "pca_scores.csv", [dict(
        subject_id=s["subject_id"], age_years=float(ages[i]),
        PC1=float(scores[i, 0]), PC2=float(scores[i, 1]), PC3=float(scores[i, 2]))
        for i, s in enumerate(subjects)])

    groups = np.minimum((ages // 10).astype(int), 8)
    training, evaluation = train_test_split(
        np.arange(len(ages)), test_size=.2, random_state=42, stratify=groups)
    assert not set(training) & set(evaluation)
    assert len(training) + len(evaluation) == len(ages)
    # Fixed settings declared before evaluation; no search on evaluation data.
    model = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.,
                                               epsilon=1., gamma="scale"))
    model.fit(scores[training], ages[training])
    baseline = DummyRegressor(strategy="median").fit(scores[training], ages[training])
    predicted = model.predict(scores)
    baseline_pred = baseline.predict(scores)
    result = dict(
        interpretation=LIMITATION, subjects=len(ages),
        age_range=[float(ages.min()), float(ages.max())],
        selection={**selection_method, **selection},
        pca_input_shape=[len(ages), int(keep.sum())],
        pca_features="individual voxel consistency values; full-cohort preprocessing",
        explained_variance_ratio_first3=pca["explained_variance_ratio"][:3].tolist(),
        svr_inputs=["PC1", "PC2", "PC3"],
        split=dict(training_n=len(training), evaluation_n=len(evaluation),
                   seed=42, evaluation_fraction=.2, stratify="50-59,60-69,70-79,80+"),
        svr=dict(kernel="rbf", C=10., epsilon_years=1., gamma="scale",
                 score_scaling="StandardScaler fitted on training subjects only",
                 hyperparameter_search=False),
        training_svr=metrics(ages[training], predicted[training]),
        evaluation_svr=metrics(ages[evaluation], predicted[evaluation]),
        evaluation_baseline=metrics(ages[evaluation], baseline_pred[evaluation]),
        baseline_training_median_age=float(np.median(ages[training])),
        versions=dict(numpy=np.__version__, scipy=scipy.__version__,
                      sklearn=sklearn.__version__),
    )
    by_group = []
    for group in sorted(set(groups)):
        idx = evaluation[groups[evaluation] == group]
        if not len(idx):
            continue
        by_group.append(dict(age_group=f"{group*10}+" if group == 8 else f"{group*10}-{group*10+9}",
                             n=len(idx), **metrics(ages[idx], predicted[idx]),
                             baseline_mae_years=float(mean_absolute_error(ages[idx], baseline_pred[idx]))))
    result["evaluation_by_age_group"] = by_group
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_rows(out / "evaluation_by_age_group.csv", by_group)
    train_mask = np.zeros(len(ages), dtype=bool)
    train_mask[training] = True
    write_rows(out / "predictions.csv", [dict(
        subject_id=s["subject_id"], split="training" if train_mask[i] else "evaluation",
        age_years=float(ages[i]), predicted_age=float(predicted[i]),
        error_years=float(predicted[i]-ages[i]), baseline_age=float(baseline_pred[i]))
        for i, s in enumerate(subjects)])
    joblib.dump(model, out / "svr_from_pc_scores.joblib")

    plot_results(ages, predicted, evaluation, result, out)
    print(json.dumps(result, indent=2), flush=True)


def plot_results(ages, predicted, evaluation, result, out):
    """Describe evaluation predictions with an OLS line; do not recalibrate SVR."""
    fit = scipy.stats.linregress(ages[evaluation], predicted[evaluation])
    line_x = np.array([ages[evaluation].min(), ages[evaluation].max()])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    low, high = ages.min()-2, ages.max()+2
    axes[0].scatter(ages[evaluation], predicted[evaluation], s=20, alpha=.65)
    axes[0].plot([low, high], [low, high], "k--", lw=1, label="Perfect prediction (y = x)")
    axes[0].plot(line_x, fit.intercept + fit.slope*line_x, color="tab:red", lw=2,
                 label=f"Evaluation OLS: y = {fit.slope:.3f}x {fit.intercept:+.2f}")
    axes[0].axhline(result["baseline_training_median_age"], color="gray", ls=":", label="Median baseline")
    axes[0].set(xlabel="Chronological age (years)", ylabel="Predicted age (years)",
                title=f"Evaluation n={len(evaluation)}; MAE={result['evaluation_svr']['mae_years']:.2f} years",
                xlim=(low, high), ylim=(low, high))
    axes[0].legend(fontsize=8)
    axes[1].scatter(ages[evaluation], predicted[evaluation]-ages[evaluation], s=20, alpha=.65)
    axes[1].axhline(0, color="black", ls="--", lw=1)
    axes[1].set(xlabel="Chronological age (years)", ylabel="Predicted minus actual age (years)",
                title="Evaluation errors by age")
    fig.suptitle("Exploratory SVR: full-cohort top-20% PCA (PC1-PC3)\nAge-informed selection and PCA include evaluation subjects", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "exploratory_svr.jpg", dpi=160)
    plt.close(fig)
    print(json.dumps(dict(evaluation_ols_slope=float(fit.slope),
                          evaluation_ols_intercept=float(fit.intercept),
                          plot=str(out / "exploratory_svr.jpg"))), flush=True)


def replot_saved(out):
    result = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    with (out / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ages = np.array([float(row["age_years"]) for row in rows])
    predicted = np.array([float(row["predicted_age"]) for row in rows])
    evaluation = np.array([i for i, row in enumerate(rows) if row["split"] == "evaluation"])
    plot_results(ages, predicted, evaluation, result, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_DIR / "outputs/exploratory_top20_pca_svr")
    parser.add_argument("--plot-only", action="store_true",
                        help="Regenerate the figure from saved predictions without retraining")
    args = parser.parse_args()
    if args.plot_only:
        replot_saved(args.output_dir)
    else:
        run(args)
