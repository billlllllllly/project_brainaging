"""Independent JHU-label SVRs with training-only, 50%-variance PCA."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from exploratory_pca_svr import metrics, write_rows
from voxel_age_association import read_subjects
from voxel_histograms import PROJECT_DIR
from voxel_top_pca import fit_pca


def transform_pca(values, pca):
    """Apply stored training imputation, feature mask, scales and PCA basis."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(pca["feature_keep"]):
        raise ValueError("Voxel columns must match the fitted regional PCA")
    keep = pca["feature_keep"]
    part = values[:, keep]
    filled = np.where(np.isfinite(part) & (part != 0), part, pca["feature_mean"][keep])
    z = (filled-pca["feature_mean"][keep])/pca["feature_sd"][keep]
    return (z-pca["standardized_center"]) @ pca["weights"].T


def fit_training_pca(values):
    """Fit only the supplied training rows; retain the minimum PCs reaching 50%."""
    pca = fit_pca(values, components=min(values.shape))
    k = pca["components_for_50"]
    if not 1 <= k <= pca["numerical_rank"]:
        raise ValueError("50% threshold exceeds usable PCA rank")
    pca["scores"] = pca["scores"][:, :k].copy()
    for key in ("weights", "feature_correlations"):
        pca[key] = pca[key][:k].copy()
    pca["retained_components"] = k
    pca["reconstruction_residual_fraction"] = float(1-pca["explained_variance_ratio"][:k].sum())
    np.testing.assert_allclose(transform_pca(values, pca), pca["scores"], atol=1e-9)
    return pca


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_saved(out):
    """Recheck every saved regional artifact and recompute metrics arithmetically."""
    result = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    rows = read_rows(out / "predictions.csv")
    split = read_rows(out / "split.csv")
    ages = np.array([float(r["age_years"]) for r in rows])
    summaries = read_rows(out / "region_metrics.csv")
    groups = read_rows(out / "evaluation_by_age_group.csv")
    assert len(result["regions"]) == len(summaries) == 50
    assert [r["label_id"] for r in result["regions"]] == list(range(1, 51))
    sources = []
    for record in result["regions"]:
        label = record["label_id"]
        folder = out / f"label_{label:02d}"
        with np.load(folder / "pca.npz", allow_pickle=False) as pca:
            training, evaluation = pca["training_indices"], pca["evaluation_indices"]
            assert not set(training) & set(evaluation)
            assert sorted([*training, *evaluation]) == list(range(len(ages)))
            np.testing.assert_array_equal(pca["subject_ids"], [r["subject_id"] for r in rows])
            np.testing.assert_array_equal(pca["ages"], ages)
            for name, index in (("training", training), ("evaluation", evaluation)):
                assert all(rows[i]["split"] == name for i in index)
                assert [r["subject_id"] for r in split if r["split"] == name] == pca["subject_ids"][index].tolist()
            scores = pca["scores"]
            k = record["n_components"]
            cumulative = np.cumsum(pca["explained_variance_ratio"])
            assert cumulative[k-1] >= .5 and (k == 1 or cumulative[k-2] < .5)
            assert scores.shape == (len(ages), k)
            assert len(pca["source_indices"]) == record["atlas_voxels"]
            assert int(pca["feature_keep"].sum()) == record["usable_voxels"]
            assert np.all(pca["feature_valid_n"][pca["feature_keep"]] >= 2)
            sources.extend(pca["source_indices"].tolist())
            np.testing.assert_allclose(pca["weights"]@pca["weights"].T, np.eye(k), atol=1e-10)
            np.testing.assert_allclose(scores[training].mean(0), 0., atol=1e-10)
            variances = pca["singular_values"][:k]**2/(len(training)-1)
            np.testing.assert_allclose(np.cov(scores[training], rowvar=False), np.diag(variances) if k > 1 else variances[0], atol=1e-8)
            np.testing.assert_allclose((pca["singular_values"]**2).sum()/(len(training)-1), record["usable_voxels"], atol=1e-8)
            model = joblib.load(folder / "svr.joblib")
            np.testing.assert_allclose(model[0].mean_, scores[training].mean(0), atol=1e-10)
            np.testing.assert_allclose(model[0].var_, scores[training].var(0), atol=1e-10)
            predicted = np.array([float(r[f"predicted_label_{label:02d}"]) for r in rows])
            np.testing.assert_allclose(model.predict(scores), predicted, atol=1e-10)
            for name, index in (("training", training), ("evaluation", evaluation)):
                actual, pred = ages[index], predicted[index]
                error = pred-actual
                manual = dict(mae_years=float(np.abs(error).mean()), rmse_years=float(np.sqrt((error**2).mean())),
                              r2=float(1-(error**2).sum()/((actual-actual.mean())**2).sum()), mean_error_years=float(error.mean()))
                for key, value in manual.items():
                    np.testing.assert_allclose(value, record[name][key], atol=1e-12)
                    np.testing.assert_allclose(value, float(summaries[label-1][f"{name}_{key}"]), atol=1e-12)
            for group in [g for g in groups if int(g["label_id"]) == label]:
                decade = int(group["age_group"][:2])
                index = evaluation[np.minimum((ages[evaluation]//10)*10, 80) == decade]
                assert len(index) == int(group["n"])
                for key, value in metrics(ages[index], predicted[index]).items():
                    np.testing.assert_allclose(value, float(group[key]), atol=1e-12)
        figure = PROJECT_DIR / f"docs/figures/label_pca_svr/label_{label:02d}_svr.jpg"
        assert figure.read_bytes() == (out / figure.name).read_bytes()
    assert len(sources) == len(set(sources)) == 21118
    verification = dict(labels_verified=50, subjects_verified=len(rows), atlas_voxels_verified=len(sources),
                        checks=["subject and split order", "minimum PCs reaching 50%", "PCA orthogonality, centering and spectrum", "training-only PC scaler", "saved model predictions", "independent arithmetic metrics", "per-age-group metrics", "figure copies"])
    (out / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(json.dumps(verification), flush=True)


def render(out, result, rows):
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    figures = PROJECT_DIR / "docs/figures/label_pca_svr"
    figures.mkdir(parents=True, exist_ok=True)
    ages = np.array([float(r["age_years"]) for r in rows])
    evaluation = np.array([r["split"] == "evaluation" for r in rows])
    actual = ages[evaluation]
    ranked = sorted(result["regions"], key=lambda r:r["evaluation"]["mae_years"])
    fig, ax = plt.subplots(figsize=(12, 14))
    y = np.arange(len(ranked))
    ax.barh(y, [r["evaluation"]["mae_years"] for r in ranked], color="steelblue")
    ax.set_yticks(y, [f'{r["label_id"]:02d} {r["name_zh"]} (PC={r["n_components"]})' for r in ranked], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(result["baseline_evaluation"]["mae_years"], color="darkred", ls="--", label="Training-median baseline")
    ax.set(xlabel="Evaluation MAE (years)", title="各 label：訓練集 PCA 累計變異 ≥50% → 獨立 SVR")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "label_comparison.jpg", dpi=150)
    plt.close(fig)
    shutil.copy2(out / "label_comparison.jpg", figures / "label_comparison.jpg")
    low, high = ages.min()-2, ages.max()+2
    all_errors = np.concatenate([np.array([float(row[f'predicted_label_{r["label_id"]:02d}']) for row in rows])[evaluation]-actual for r in ranked])
    error_limits = (min(-2, all_errors.min()-1), max(2, all_errors.max()+1))
    for r in result["regions"]:
        label = r["label_id"]
        predicted = np.array([float(row[f"predicted_label_{label:02d}"]) for row in rows])[evaluation]
        fig, (ax, residual) = plt.subplots(1, 2, figsize=(11, 5))
        ax.scatter(actual, predicted, s=16, alpha=.6)
        ax.plot([low, high], [low, high], "k--", label="y = x")
        fit = r["evaluation_ols"]
        x = np.array([actual.min(), actual.max()])
        ax.plot(x, fit["intercept"]+fit["slope"]*x, color="tab:red", label=f'OLS y={fit["slope"]:.3f}x{fit["intercept"]:+.2f}')
        ax.axhline(result["baseline_age"], color="gray", ls=":", label="Median baseline")
        ax.set(xlabel="Chronological age (years)", ylabel="Predicted age (years)", xlim=(low, high), ylim=(low, high), title=f'MAE={r["evaluation"]["mae_years"]:.3f}; R²={r["evaluation"]["r2"]:.3f}')
        ax.legend(fontsize=8)
        residual.scatter(actual, predicted-actual, s=16, alpha=.6)
        residual.axhline(0, color="black", ls="--")
        residual.set(xlabel="Chronological age (years)", ylabel="Predicted − actual age (years)", xlim=(low, high), ylim=error_limits)
        fig.suptitle(f'Label {label}: {r["name_zh"]}\nTraining-only PCA: {r["n_components"]} PCs, {r["cumulative_explained_variance"]:.2%} variance')
        fig.tight_layout()
        filename = f"label_{label:02d}_svr.jpg"
        fig.savefig(out / filename, dpi=140)
        plt.close(fig)
        shutil.copy2(out / filename, figures / filename)
    lines = ["# 各 label：訓練集 PCA 50% 與年齡 SVR", "", "本次依更正設定：JHU labels 1–50 各自使用全部 voxel，各自建立 PCA 與 SVR。", "",
             f'同一批 {result["subjects"]} 位受試者，沿用既有 {result["split"]["training_n"]} training / {result["split"]["evaluation_n"]} evaluation 分組與原 training row order。', "",
             "- 每個 label 的補值平均、可用 voxel 判定、補值後 sample-SD 標準化與 exact SVD PCA **只由 training subjects 估計**。evaluation 只套用固定轉換。",
             "- 全部 atlas voxel 均納入候選，不做年齡顯著性或 top-20% 篩選；exact zero/nonfinite 為缺失，值 >2 保留。training 中少於 2 筆有效值、全缺失或常數的欄位排除，不因 evaluation 值變動而恢復。",
             "- 各 label 取 training 累計解釋變異首次 ≥50% 的最少 PC 數；不是固定 50 個 PC，也不是解釋 50% 年齡變異。",
             '- PC scores 再用 training-only StandardScaler；RBF SVR、C=10、epsilon=1 year、gamma="scale"。無調參、target scaling、sample weighting、共變項調整或 bias correction。各區 PC 數與實際 gamma 不同。',
             f'- Baseline 為 training median age={result["baseline_age"]:g}；evaluation MAE={result["baseline_evaluation"]["mae_years"]:.4f} years。', "",
             "本次前處理沒有使用 evaluation 資料估計參數，但相同 evaluation split 已在先前實驗多次查看，50% 門檻亦源於先前探索；區域排名屬探索結果，並非新的獨立確認。先前全腦模型採 age-informed top-20% selection 與 full-cohort PCA，不能把差異單獨歸因於區域或 PCA。", "",
             "![各區域 MAE 比較](figures/label_pca_svr/label_comparison.jpg)", "",
             "依 evaluation MAE 排序；MAE/RMSE 單位為年，R² 可以為負值。", "",
             "| Label | 區域 | Atlas / usable voxels | PCs | 累計變異 | Training MAE | Evaluation MAE | RMSE | R² |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in ranked:
        lines.append(f'| {r["label_id"]} | [{r["name_zh"]}](figures/label_pca_svr/label_{r["label_id"]:02d}_svr.jpg) | {r["atlas_voxels"]} / {r["usable_voxels"]} | {r["n_components"]} | {r["cumulative_explained_variance"]:.2%} | {r["training"]["mae_years"]:.4f} | {r["evaluation"]["mae_years"]:.4f} | {r["evaluation"]["rmse_years"]:.4f} | {r["evaluation"]["r2"]:.4f} |')
    lines += ["", "各 label 獨立圖以相同座標範圍呈現 evaluation prediction 與 residual。紅色 OLS 線僅描述預測，沒有用來校正模型。各年齡組結果保存在 `evaluation_by_age_group.csv`；80+ 評估樣本少，請一併查看人數。", "", "重現方式：", "", "```powershell", "python src/label_pca_svr.py", "# 僅重繪已保存結果", "python src/label_pca_svr.py --plot-only", "```", "", "完整輸出：`outputs/label_pca_svr/`，包含 `metrics.json`、`region_metrics.csv`、`predictions.csv`、`evaluation_by_age_group.csv`、`split.csv`，以及各 label 的 `pca.npz`（含 scores、weights、voxel 座標、完整 variance spectrum 與 training 前處理參數）及 `svr.joblib`（PC scaler 與 SVR）。subject-level outputs 沿用專案規則不納入 Git。", "", "驗證包括 training PCA 與 sklearn 的數值對照、evaluation 改動不影響 fitted preprocessing 的測試，以及實際資料的 subject/split 對照、最少 PC 門檻、saved model predictions、training PC scaling 與獨立 metrics 重算。"]
    (PROJECT_DIR / "docs/label_pca_svr.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    root = PROJECT_DIR.parent
    _, regions, labels, coordinates, subjects, raw = read_subjects(
        root / "masked_wm_data_combined_mask", root / "paitient_age_only.csv",
        root / "JHU_ICMB_labels/JHU-ICBM-labels-2mm.nii.gz", root / "JHU_ICMB_labels/JHU-labels.xml", list(range(1, 51)))
    ids = [s["subject_id"] for s in subjects]
    ages = np.array([s["age_years"] for s in subjects])
    original = read_rows(PROJECT_DIR / "outputs/exploratory_top20_pca_svr/predictions.csv")
    assert ids == [r["subject_id"] for r in original] and len(set(ids)) == len(ids)
    np.testing.assert_array_equal(ages, [float(r["age_years"]) for r in original])
    groups = np.minimum((ages//10).astype(int), 8)
    training, evaluation = train_test_split(np.arange(len(ages)), test_size=.2, random_state=42, stratify=groups)
    mask = np.zeros(len(ages), dtype=bool)
    mask[training] = True
    np.testing.assert_array_equal(mask, [r["split"] == "training" for r in original])
    rows = [dict(subject_id=ids[i], split=original[i]["split"], age_years=float(ages[i])) for i in range(len(ages))]
    write_rows(out / "split.csv", [dict(subject_id=ids[int(i)], split=split, order_within_split=j) for split, indices in (("training", training), ("evaluation", evaluation)) for j, i in enumerate(indices)])
    baseline = float(np.median(ages[training]))
    result = dict(subjects=len(ages), split=dict(training_n=len(training), evaluation_n=len(evaluation), seed=42, stratify="50-59/60-69/70-79/80+", identical_to_prior=True),
                  settings=dict(voxels="all per label; no age-based selection", preprocessing="training only: mean imputation, sample-SD scaling, exact SVD PCA", cumulative_variance_target=.5, pc_scaling="training-only StandardScaler", kernel="rbf", C=10., epsilon_years=1., gamma="scale", tuning=False),
                  interpretation="Exploratory comparison on a previously inspected evaluation split; all fitted preprocessing uses training rows only.",
                  baseline_age=baseline, baseline_evaluation=metrics(ages[evaluation], np.full(len(evaluation), baseline)),
                  versions=dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__), regions=[])
    summaries, grouped = [], []
    for region in regions:
        label = region["label_id"]
        source = np.flatnonzero(labels == label)
        values = raw[:, source]
        with threadpool_limits(limits=4):
            pca = fit_training_pca(values[training])
            scores = transform_pca(values, pca)
        k = pca["retained_components"]
        cumulative = pca["cumulative_variance_ratio"]
        assert cumulative[k-1] >= .5 and (k == 1 or cumulative[k-2] < .5)
        model = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10., epsilon=1., gamma="scale"))
        model.fit(scores[training], ages[training])
        prediction = model.predict(scores)
        folder = out / f"label_{label:02d}"
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / "pca.npz", scores=scores, ages=ages, subject_ids=np.array(ids), training_indices=training, evaluation_indices=evaluation,
                            source_indices=source, coordinates=coordinates[source],
                            **{key:pca[key] for key in ("weights", "feature_keep", "feature_mean", "feature_sd", "standardized_center", "feature_valid_n", "explained_variance_ratio", "singular_values")})
        joblib.dump(model, folder / "svr.joblib")
        np.testing.assert_allclose(joblib.load(folder / "svr.joblib").predict(scores), prediction, atol=1e-10)
        np.testing.assert_allclose(model[0].mean_, scores[training].mean(0), atol=1e-12)
        fit = scipy.stats.linregress(ages[evaluation], prediction[evaluation])
        valid = np.isfinite(values) & (values != 0)
        record = dict(label_id=label, name=region["name"], name_zh=region["name_zh"], atlas_voxels=len(source), usable_voxels=int(pca["feature_keep"].sum()),
                      dropped_voxels=int((~pca["feature_keep"]).sum()), training_missing_entries=int((~valid[training]).sum()), evaluation_missing_entries=int((~valid[evaluation]).sum()),
                      n_components=k, numerical_rank=pca["numerical_rank"], cumulative_explained_variance=float(cumulative[k-1]), previous_cumulative_variance=float(cumulative[k-2]) if k > 1 else 0., actual_gamma=float(model[-1]._gamma),
                      training=metrics(ages[training], prediction[training]), evaluation=metrics(ages[evaluation], prediction[evaluation]), evaluation_ols=dict(slope=float(fit.slope), intercept=float(fit.intercept)))
        result["regions"].append(record)
        summaries.append({**{key:value for key,value in record.items() if not isinstance(value, dict)}, **{f"{split}_{key}":v for split in ("training", "evaluation") for key,v in record[split].items()}})
        for group in sorted(set(groups)):
            index = evaluation[groups[evaluation] == group]
            grouped.append(dict(label_id=label, age_group=f"{group*10}+" if group == 8 else f"{group*10}-{group*10+9}", n=len(index), **metrics(ages[index], prediction[index])))
        for i, row in enumerate(rows):
            row[f"predicted_label_{label:02d}"] = float(prediction[i])
        print(f'Label {label:02d}: {len(source)} voxels, {k} PCs, variance={cumulative[k-1]:.4f}, eval MAE={record["evaluation"]["mae_years"]:.4f}', flush=True)
    write_rows(out / "region_metrics.csv", summaries)
    write_rows(out / "evaluation_by_age_group.csv", grouped)
    write_rows(out / "predictions.csv", rows)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    render(out, result, rows)
    verify_saved(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs/label_pca_svr")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify_saved(args.output_dir)
    elif args.plot_only:
        render(args.output_dir, json.loads((args.output_dir / "metrics.json").read_text(encoding="utf-8")), read_rows(args.output_dir / "predictions.csv"))
    else:
        run(args.output_dir)
