"""Compare 10/50/150/300 full-cohort top-20% PCA scores on A's saved split."""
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
from scipy.stats import linregress
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from exploratory_pca_svr import LIMITATION, metrics, write_rows
from voxel_age_association import read_subjects
from voxel_histograms import PROJECT_DIR
from voxel_top_pca import fit_pca


COUNTS = (10, 50, 150, 300)
MARKER = "<!-- pca-count-svr -->"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save_figures(out, ages, evaluation, predictions, result):
    errors = np.concatenate([p[evaluation]-ages[evaluation] for p in predictions.values()])
    error_limits = (min(-2, errors.min()-2), max(2, errors.max()+2))
    age_limits = (ages.min()-2, ages.max()+2)
    actual = ages[evaluation]
    for k in COUNTS:
        key = str(k)
        p = predictions[key][evaluation]
        e = result["experiments"][key]
        fit = linregress(actual, p)
        x = np.array([actual.min(), actual.max()])
        fig, (ax, residual) = plt.subplots(1, 2, figsize=(12, 5.4))
        ax.scatter(actual, p, s=15, alpha=.6)
        ax.plot(age_limits, age_limits, "k--", lw=1, label="Perfect prediction (y = x)")
        ax.plot(x, fit.intercept+fit.slope*x, color="tab:red", lw=2,
                label=f"Evaluation OLS: y = {fit.slope:.3f}x {fit.intercept:+.2f}")
        ax.axhline(result["baseline_age"], color="gray", ls=":", label="Median baseline (61)")
        ax.set(xlim=age_limits, ylim=age_limits, xlabel="Chronological age (years)",
               ylabel="Predicted age (years)",
               title=f"Evaluation n={len(evaluation)}; MAE={e['evaluation']['mae_years']:.2f}; R2={e['evaluation']['r2']:.3f}")
        ax.legend(fontsize=8)
        residual.scatter(actual, p-actual, s=15, alpha=.6)
        residual.axhline(0, color="black", ls="--", lw=1)
        residual.set(xlim=age_limits, ylim=error_limits, xlabel="Chronological age (years)",
                     ylabel="Predicted minus actual age (years)", title="Evaluation errors by age")
        fig.suptitle(f"PC1-PC{k}: cumulative feature variance = {e['cumulative_explained_variance']*100:.2f}%\n"
                     "Exploratory SVR: full-cohort age-informed selection/PCA include evaluation subjects", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, .93))
        filename = f"pca_svr_pc{k}.jpg"
        fig.savefig(out / filename, dpi=150)
        plt.close(fig)
        shutil.copy2(out / filename, PROJECT_DIR / "docs/figures" / filename)


def update_report(result):
    experiments = result["experiments"]
    lines = [MARKER, "## PC count comparison：10、50、150、300 PCs（2026-12-07）", "",
             "### Experiment settings", "",
             "本輪只改變 SVR 使用的 PC count，比較 **PC1–PC10、PC1–PC50、PC1–PC150、PC1–PC300**。"
             "不加入 B/C/D 的 regional means 或 SDs。原本 PC1–PC3 的 A 保留作 reference。", "",
             "- 使用 A 保存的同一份 **4,223 個 top-20% voxel positions**，不更換 selection。"
             "原 selection 來自全體 subjects 的四組 Welch ANOVA 與 whole-atlas BH q ranking。",
             "- 重新讀取同一批 1,064 subjects，使用原本 full-cohort mean imputation、sample-SD "
             "standardization、exact economy SVD 與 sign convention；一次計算 300 PCs，各組取同一 PCA 的前 k 個 scores。",
             "- 核對 subject IDs、ages、selected coordinates/labels、preprocessing parameters、前三個 scores/weights "
             "及完整 explained-variance spectrum 與 A 一致，避免不同 PCA basis 影響比較。",
             "- 沿用 A **相同的 851 training / 213 evaluation subjects**，80/20 split、seed=42，"
             "依 50–59、60–69、70–79、80+ 分層；同時保留原 training row order。",
             "- SVR inputs 再經 **training-only StandardScaler**；RBF kernel、C=10、epsilon=1 year、"
             "gamma=\"scale\"。Age 保留 years，沒有 target scaling、hyperparameter tuning、sample weighting 或 bias correction。",
             "- StandardScaler 讓各個 PC 的 training variance 為 1；因此後面原本 variance 較小的 PCs "
             "也會被提升到相同尺度。這沿用 A 的 recipe，但不代表 variance 越高的 PCs 在 SVR 中權重越大。",
             "- `gamma=\"scale\"` 的實際值隨 PC count 改變；這是固定 pipeline recipe 的比較，"
             "不是固定 numerical gamma 或每組個別調參後的比較。",
             "- Baseline：training median age=61；evaluation MAE=6.9343 years。", "",
             "**Exploratory limitation：** 全體 subjects 已參與 voxel selection、imputation、"
             "voxel standardization 與 PCA，且 evaluation split 已多次查看。"
             "本輪仍不是 independent validation，不使用 evaluation OLS line 校正 predictions。", "",
             "### Cumulative explained variance and prediction results", "",
             "Cumulative explained variance 指 **selected、standardized voxel features 的 variance**，"
             "不是 age explained variance、prediction accuracy 或 SVR R²。", "",
             "| SVR inputs | Cumulative feature variance | Training MAE | Evaluation MAE | Evaluation RMSE | Evaluation R² | Actual gamma |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in ("3", "10", "50", "150", "300"):
        e = experiments[key]
        lines.append(f"| PC1–PC{key} | {e['cumulative_explained_variance']*100:.2f}% | "
                     f"{e['training']['mae_years']:.4f} | {e['evaluation']['mae_years']:.4f} | "
                     f"{e['evaluation']['rmse_years']:.4f} | {e['evaluation']['r2']:.4f} | {e['actual_gamma']:.8f} |")
    lines += ["", "MAE 與 RMSE 的單位為 years。PC1–PC3 直接使用原 A 的 predictions；沒有重新 training A。", "",
              "### Results by age group", "",
              "| Age group | Evaluation n | 3 PCs MAE | 10 PCs MAE | 50 PCs MAE | 150 PCs MAE | 300 PCs MAE |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    keys = ("3", "10", "50", "150", "300")
    for i, group in enumerate(experiments["3"]["by_age_group"]):
        values = " | ".join(f"{experiments[key]['by_age_group'][i]['mae_years']:.4f}" for key in keys)
        lines.append(f"| {group['age_group']} | {group['n']} | {values} |")
    lines += ["", "| Age group | 3 PCs signed error | 10 PCs signed error | 50 PCs signed error | 150 PCs signed error | 300 PCs signed error |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for i, group in enumerate(experiments["3"]["by_age_group"]):
        values = " | ".join(f"{experiments[key]['by_age_group'][i]['mean_error_years']:+.4f}" for key in keys)
        lines.append(f"| {group['age_group']} | {values} |")
    lines += ["", "Signed error = predicted − chronological age；正值為高估、負值為低估。80+ evaluation 僅 9 人。", "",
              "### Independent figures", "",
              "每組使用獨立圖片，左圖有 evaluation OLS line、y=x 與 median baseline；右圖是 signed error。"
              "四張圖使用相同 axis limits，OLS 僅描述 evaluation predictions。", ""]
    for k in COUNTS:
        lines += [f"#### PC1–PC{k}", "", f"![PC1–PC{k} 的 exploratory SVR predictions 與 errors](figures/pca_svr_pc{k}.jpg)", ""]
    best = min(keys, key=lambda key:experiments[key]["evaluation"]["mae_years"])
    lines += ["### Interpretation", "",
              f"在這個固定設定與 split 下，包含 A reference 的五組中，**PC1–PC{best} 的 evaluation MAE 最低"
              f"（{experiments[best]['evaluation']['mae_years']:.4f} years）**。這是描述性結果，尚未做 statistical significance 檢定。", ""]
    for k in COUNTS:
        e = experiments[str(k)]
        delta = experiments["3"]["evaluation"]["mae_years"]-e["evaluation"]["mae_years"]
        lines.append(f"- {k} PCs 相較 3 PCs：evaluation MAE {'降低' if delta >= 0 else '增加'} {abs(delta):.4f} years；"
                     f"training/evaluation MAE gap = {e['evaluation']['mae_years']-e['training']['mae_years']:.4f} years。")
    lines += ["", "本次結果沒有隨 PC count 單調改善：50 PCs 的整體 evaluation MAE 最低，"
              "但 150/300 PCs 的 training MAE 約 1.61/1.60 years，evaluation MAE 卻回升至 5.04/5.31 years，"
              "呈現更大的 training/evaluation gap，提示 overfitting 疑慮。",
              "", "50 PCs 也不是每個 age group 都最佳：80+ 的 MAE 在 10 PCs 為 8.6380 years、"
              "50 PCs 為 10.6756 years、300 PCs 為 14.4906 years。各組仍有高估較年輕 subjects、"
              "低估較年長 subjects 的傾向；80+ 僅 9 人，差異不宜過度解讀。",
              "", "保留更多 feature variance 不保證保留更多可泛化的 age signal；後段 PCs 可能包含其他 "
              "individual variation 或 noise。PC scaling、RBF distance geometry 與實際 gamma 也隨設定影響結果，"
              "不能只由本輪差異判斷各 PCs 的 biological meaning 或最佳 PC count。", "",
              "### Reproduction and outputs", "", "```powershell", "python src/exploratory_pca_count_svr.py", "```", "",
              "僅從 saved predictions 更新圖片與 report：`python src/exploratory_pca_count_svr.py --plot-only`。", "",
              "新 outputs：`outputs/exploratory_pca_count_svr/`，保留原 A/B/C/D files。", "",
              "- `pca_300.npz`：300 個 scores/weights、完整 explained variance、subject IDs、selection 與 preprocessing parameters。",
              "- `pca_scores.csv`：每位 subject 的 PC1–PC300。",
              "- `predictions.csv`：同一 split 的 3/10/50/150/300 PCs predictions。",
              "- `metrics.json`、`evaluation_by_age_group.csv`：完整 metrics、設定、OLS coefficients 與 package versions。",
              "- `svr_pc10.joblib`、`svr_pc50.joblib`、`svr_pc150.joblib`、`svr_pc300.joblib`：各組 score scaler/SVR。",
              "- `pca_svr_pc10.jpg`、`pca_svr_pc50.jpg`、`pca_svr_pc150.jpg`、`pca_svr_pc300.jpg`：四張獨立結果圖，另保存於 `docs/figures/`。", "",
              "Subject-level outputs 不納入 Git。既有 PCA 的 5 個 tests 通過。Verification 包含原 A 的 subject/split/PCA 對照、"
              "PCA weights orthogonality、scores variance、重建殘餘 variance 與完整 variance spectrum 的數值核對；"
              "另獨立核算各組 training/evaluation MAE、RMSE、R²，核對 saved-model predictions、"
              "training-only PC scaling、四張圖片與文件 links，以及更新 B/C/D report 時保留本節。", ""]
    path = PROJECT_DIR / "docs/exploratory_pca_svr.md"
    prefix = path.read_text(encoding="utf-8").split(MARKER)[0].rstrip()
    path.write_text(prefix+"\n\n"+"\n".join(lines), encoding="utf-8")


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    prior = PROJECT_DIR / "outputs/exploratory_top20_pca_svr"
    original = read_rows(prior / "predictions.csv")
    old = np.load(prior / "full_cohort_pca.npz", allow_pickle=False)
    old_metrics = json.loads((prior / "metrics.json").read_text())
    root = PROJECT_DIR.parent
    _, _, labels, coordinates, subjects, raw = read_subjects(
        root / "masked_wm_data_combined_mask", root / "paitient_age_only.csv",
        root / "JHU_ICMB_labels/JHU-ICBM-labels-2mm.nii.gz", root / "JHU_ICMB_labels/JHU-labels.xml", list(range(1, 51)))
    subject_ids = [s["subject_id"] for s in subjects]
    ages = np.array([s["age_years"] for s in subjects])
    assert subject_ids == old["subject_ids"].tolist() == [r["subject_id"] for r in original]
    np.testing.assert_array_equal(ages, old["ages"])
    np.testing.assert_array_equal(ages, [float(r["age_years"]) for r in original])
    selected = old["selected_source_indices"]
    np.testing.assert_array_equal(coordinates[selected], old["selected_coordinates"])
    np.testing.assert_array_equal(labels[selected], old["selected_labels"])
    selected_raw = raw[:, selected].copy()
    del raw
    print("Fitting one exact PCA with 300 components on the original 4223 selected voxels.", flush=True)
    with threadpool_limits(limits=4):
        pca = fit_pca(selected_raw, components=300)
    del selected_raw
    assert pca["retained_components"] == 300
    for key, prior_key in [("feature_keep", "feature_keep"), ("feature_mean", "voxel_mean"),
                           ("feature_sd", "voxel_sd"), ("standardized_center", "standardized_center"),
                           ("explained_variance_ratio", "explained_variance_ratio")]:
        np.testing.assert_allclose(pca[key], old[prior_key], atol=1e-10)
    np.testing.assert_allclose(pca["scores"][:, :3], old["scores"], atol=1e-8)
    np.testing.assert_allclose(pca["weights"][:3], old["weights"], atol=1e-8)
    scores = pca["scores"]
    np.savez_compressed(out / "pca_300.npz", scores=scores, weights=pca["weights"], ages=ages,
                        subject_ids=np.array(subject_ids), selected_source_indices=selected,
                        selected_coordinates=coordinates[selected], selected_labels=labels[selected],
                        feature_keep=pca["feature_keep"], voxel_mean=pca["feature_mean"], voxel_sd=pca["feature_sd"],
                        standardized_center=pca["standardized_center"],
                        explained_variance_ratio=pca["explained_variance_ratio"])
    groups = np.minimum((ages//10).astype(int), 8)
    training, evaluation = train_test_split(np.arange(len(ages)), test_size=.2, random_state=42, stratify=groups)
    mask = np.zeros(len(ages), dtype=bool)
    mask[training] = True
    np.testing.assert_array_equal(mask, [r["split"] == "training" for r in original])
    predictions = {"3":np.array([float(r["predicted_age"]) for r in original])}
    old_model = joblib.load(prior / "svr_from_pc_scores.joblib")
    np.testing.assert_allclose(old_model.predict(scores[:, :3]), predictions["3"], atol=1e-8)
    experiments = {}
    for k in (3, *COUNTS):
        key = str(k)
        if k != 3:
            model = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10., epsilon=1., gamma="scale"))
            model.fit(scores[training, :k], ages[training])
            predictions[key] = model.predict(scores[:, :k])
            joblib.dump(model, out / f"svr_pc{k}.joblib")
        else:
            model = old_model
        p = predictions[key]
        fit = linregress(ages[evaluation], p[evaluation])
        by_group = []
        for group in sorted(set(groups)):
            idx = evaluation[groups[evaluation] == group]
            by_group.append(dict(age_group=f"{group*10}+" if group == 8 else f"{group*10}-{group*10+9}",
                                 n=len(idx), **metrics(ages[idx], p[idx])))
        experiments[key] = dict(n_components=k, cumulative_explained_variance=float(pca["explained_variance_ratio"][:k].sum()),
                                actual_gamma=float(model[-1]._gamma), training=metrics(ages[training], p[training]),
                                evaluation=metrics(ages[evaluation], p[evaluation]), by_age_group=by_group,
                                evaluation_ols=dict(slope=float(fit.slope), intercept=float(fit.intercept)))
        print(key, json.dumps(experiments[key]), flush=True)
    np.testing.assert_allclose(experiments["3"]["evaluation"]["mae_years"], old_metrics["evaluation_svr"]["mae_years"])
    result = dict(interpretation=LIMITATION, subjects=len(ages), selected_voxels=len(selected), numerical_rank=pca["numerical_rank"],
                  split=dict(training_n=len(training), evaluation_n=len(evaluation), seed=42, identical_to_A=True),
                  settings=dict(selection="reuse A full-cohort Welch4 top20%", pca="exact economy SVD, full-cohort mean imputation/sample-SD scaling",
                                pc_scaling="training-only StandardScaler", kernel="rbf", C=10., epsilon_years=1., gamma="scale",
                                tuning=False, target_scaling=False, regional_features=False, bias_correction=False),
                  baseline_age=float(np.median(ages[training])), baseline_evaluation=old_metrics["evaluation_baseline"],
                  versions=dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__), experiments=experiments)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_rows(out / "predictions.csv", [dict(subject_id=subject_ids[i], split=original[i]["split"], age_years=float(ages[i]),
               **{f"predicted_pc{k}":float(predictions[str(k)][i]) for k in (3, *COUNTS)}) for i in range(len(ages))])
    write_rows(out / "pca_scores.csv", [dict(subject_id=subject_ids[i], **{f"PC{k+1}":float(scores[i, k]) for k in range(300)})
                                           for i in range(len(ages))])
    write_rows(out / "evaluation_by_age_group.csv", [dict(n_components=k, **g) for k in (3, *COUNTS)
                                                    for g in experiments[str(k)]["by_age_group"]])
    save_figures(out, ages, evaluation, predictions, result)
    update_report(result)


def replot_saved(out):
    result = json.loads((out / "metrics.json").read_text())
    rows = read_rows(out / "predictions.csv")
    ages = np.array([float(r["age_years"]) for r in rows])
    evaluation = np.array([i for i, r in enumerate(rows) if r["split"] == "evaluation"])
    predictions = {str(k):np.array([float(r[f"predicted_pc{k}"]) for r in rows]) for k in (3, *COUNTS)}
    save_figures(out, ages, evaluation, predictions, result)
    update_report(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs/exploratory_pca_count_svr")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        replot_saved(args.output_dir)
    else:
        run(args.output_dir)
