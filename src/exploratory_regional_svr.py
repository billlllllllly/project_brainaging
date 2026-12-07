"""Compare B/C/D regional SVRs against saved A on the identical subject split."""
import argparse
import csv
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel
import numpy as np
import scipy
import sklearn
from scipy.stats import linregress
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from exploratory_pca_svr import metrics, write_rows
from voxel_age_association import read_subjects
from voxel_histograms import PROJECT_DIR


DESCRIPTIONS = {
    "A": "PC1-PC3 (full-cohort PCA)",
    "B": "50 regional means",
    "C": "50 regional means + 50 regional SDs",
    "D": "PC1-PC3 + 50 regional means + 50 regional SDs",
}
REPORT_MARKER = "<!-- regional-svr-comparison -->"


def regional_features(values, labels):
    """Per-subject summaries; exact zero/nonfinite are missing; retain >2."""
    means = np.full((len(values), 50), np.nan)
    sds = means.copy()
    counts = np.zeros(means.shape, dtype=int)
    for column, label in enumerate(range(1, 51)):
        part = values[:, labels == label]
        if not part.shape[1]:
            raise ValueError(f"Atlas label {label} is missing")
        valid = np.isfinite(part) & (part != 0)
        n = valid.sum(axis=1)
        mean = np.divide(np.where(valid, part, 0).sum(axis=1), n,
                         out=np.full(len(part), np.nan), where=n > 0)
        residual = np.where(valid, part - mean[:, None], 0)
        variance = np.divide((residual**2).sum(axis=1), n,
                             out=np.full(len(part), np.nan), where=n > 0)
        means[:, column], sds[:, column], counts[:, column] = mean, np.sqrt(variance), n
    return means, sds, counts


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def comparison_plot(out, ages, evaluation, predictions, results):
    low, high = ages.min()-2, ages.max()+2
    errors = np.concatenate([p[evaluation]-ages[evaluation] for p in predictions.values()])
    error_limits = (min(-2, errors.min()-2), max(2, errors.max()+2))
    for name in "ABCD":
        fig, (ax, residual) = plt.subplots(1, 2, figsize=(12, 5.4))
        p = predictions[name][evaluation]
        actual = ages[evaluation]
        fit = linregress(actual, p)
        x = np.array([actual.min(), actual.max()])
        ax.scatter(actual, p, s=15, alpha=.6)
        ax.plot([low, high], [low, high], "k--", lw=1, label="Perfect prediction")
        ax.plot(x, fit.intercept+fit.slope*x, color="tab:red", lw=2,
                label=f"Evaluation OLS: y = {fit.slope:.3f}x {fit.intercept:+.2f}")
        ax.axhline(61, color="gray", ls=":", label="Median baseline (61)")
        ax.set(xlim=(low, high), ylim=(low, high), xlabel="Chronological age (years)",
               ylabel="Predicted age (years)",
               title=f"Evaluation n={len(evaluation)}; MAE={results[name]['evaluation']['mae_years']:.2f}; R2={results[name]['evaluation']['r2']:.3f}")
        ax.legend(fontsize=8)
        residual.scatter(actual, p-actual, s=15, alpha=.6)
        residual.axhline(0, color="black", ls="--", lw=1)
        residual.set(xlim=(low, high), ylim=error_limits,
                     xlabel="Chronological age (years)",
                     ylabel="Predicted minus actual age (years)", title=f"{name}: evaluation errors")
        limitation = ("Full-cohort age-informed PCA includes evaluation subjects" if name in "AD"
                      else "Training-only imputation/scaling; evaluation set already inspected")
        fig.suptitle(f"{name}: {DESCRIPTIONS[name]}\nExploratory SVR: {limitation}", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, .93))
        fig.savefig(out / f"regional_svr_{name}.jpg", dpi=150)
        plt.close(fig)


def update_report(result):
    r = result["experiments"]
    lines = [REPORT_MARKER, "## B、C、D：Regional features comparison（2026-12-01）", "",
             "### Experiment settings", "",
             "沿用 A 的 **同一批 851 位 training / 213 位 evaluation subjects**，"
             "random seed 42、80/20 split、依 50–59 / 60–69 / 70–79 / 80+ 分層。"
             "程式逐一核對 subject IDs、ages 與原本 split；A predictions 直接讀取原檔，沒有重新 training。", "",
             "| Experiment | SVR inputs | Feature count |",
             "| --- | --- | ---: |",
             "| A（原本） | PC1–PC3 | 3 |",
             "| B | 50 個 JHU regional means | 50 |",
             "| C | 50 個 regional means + 50 個 regional SDs | 100 |",
             "| D | PC1–PC3 + 50 個 regional means + 50 個 regional SDs | 103 |", "",
             "Regional features 使用 **完整 JHU labels 1–50 內的所有 atlas positions**，"
             "不是只使用 top-20% selected voxels。每位 subject、每個 region 分別計算：", "",
             "- Mean：該 region 有效 consistency values 的 arithmetic mean。",
             "- SD：同一組有效 values 的 population SD（ddof=0），描述 region 內 spatial variation。",
             "- 精確 0、NaN、Inf 排除；大於 2 的 values 保留，不 clipping。"
             "沒有有效 voxels 時該 region 記為 missing；僅一個有效 voxel 時 SD=0。",
             "- 不把 atlas voxel count、valid count、subject ID、age 或 age group 當成 input features。", "",
             "B/C/D pipeline：**training-only mean imputation → training-only StandardScaler → RBF SVR**。"
             "固定 C=10、epsilon=1 year、gamma=\"scale\"；沒有 hyperparameter search、"
             "PC block reweighting、sample weighting 或 age-bias correction。", "",
             "`gamma=\"scale\"` 是相同規則，但 standardization 後各 model 的實際 gamma "
             "會隨 feature count 改變；因此這是固定 pipeline recipe 的比較，並未逐 model 最佳化。", "",
             "| Experiment | Actual fitted gamma | Missing feature entries（all subjects） |",
             "| --- | ---: | ---: |"]
    for name in "ABCD":
        lines.append(f"| {name} | {r[name]['actual_gamma']:.8f} | {r[name]['missing_entries']} |")
    lines += ["", "### Overall results", "",
              "Baseline 沿用 training median age = 61；evaluation MAE=6.9343 years、"
              "RMSE=8.8347 years、R²=-0.0304。", "",
              "| Experiment | Training MAE | Evaluation MAE | Evaluation RMSE | Evaluation R² | MAE 減少量 vs. A |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in "ABCD":
        e = r[name]["evaluation"]
        lines.append(f"| {name} | {r[name]['training']['mae_years']:.4f} | {e['mae_years']:.4f} | "
                     f"{e['rmse_years']:.4f} | {e['r2']:.4f} | {r['A']['evaluation']['mae_years']-e['mae_years']:+.4f} |")
    lines += ["", "MAE、RMSE 與 MAE 減少量的單位為 years；減少量為正表示優於 A。", "",
              "#### A：PC1–PC3", "",
              "![A：PC1–PC3 的 SVR predictions 與 errors](figures/regional_svr_A.jpg)", "",
              "#### B：Regional means", "",
              "![B：50 regional means 的 SVR predictions 與 errors](figures/regional_svr_B.jpg)", "",
              "#### C：Regional means + SDs", "",
              "![C：Regional means 加 SDs 的 SVR predictions 與 errors](figures/regional_svr_C.jpg)", "",
              "#### D：PC1–PC3 + regional means + SDs", "",
              "![D：PC1–PC3 加 regional means 與 SDs 的 SVR predictions 與 errors](figures/regional_svr_D.jpg)", "",
              "各張圖片的左圖為 predicted vs. chronological age，紅線是 evaluation OLS regression，"
              "黑色虛線為 y=x，灰色點線為 baseline。右圖為 signed error。"
              "四張圖片使用一致的 axis limits，OLS lines 僅供描述，沒有修正 predictions。", "",
              "### Results by age group", "",
              "| Age group | Evaluation n | A MAE | B MAE | C MAE | D MAE |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for i, group in enumerate(r["A"]["by_age_group"]):
        values = " | ".join(f"{r[name]['by_age_group'][i]['mae_years']:.4f}" for name in "ABCD")
        lines.append(f"| {group['age_group']} | {group['n']} | {values} |")
    lines += ["", "| Age group | A mean signed error | B mean signed error | C mean signed error | D mean signed error |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for i, group in enumerate(r["A"]["by_age_group"]):
        values = " | ".join(f"{r[name]['by_age_group'][i]['mean_error_years']:+.4f}" for name in "ABCD")
        lines.append(f"| {group['age_group']} | {values} |")
    lines += ["", "正 signed error 表示高估；負值表示低估。80+ evaluation 只有 9 人，"
              "不能將該組的差異視為穩定結論。", "", "### Interpretation and limitations", ""]
    best = min(r, key=lambda k: r[k]["evaluation"]["mae_years"])
    lines.append(f"本次固定設定中，**{best} 的 evaluation MAE 最低（{r[best]['evaluation']['mae_years']:.4f} years）**。"
                 "這是單次、已反覆查看的 evaluation split 的描述性比較，沒有 statistical significance 或 external validation 的主張。")
    lines.append("")
    for first, second, meaning in [("A", "B", "以 regional means 取代三個 PCs"),
                                    ("B", "C", "加入 regional SDs"),
                                    ("C", "D", "再加入 PC1–PC3")]:
        delta = r[first]["evaluation"]["mae_years"]-r[second]["evaluation"]["mae_years"]
        lines.append(f"- {first} → {second}：{meaning}，evaluation MAE {'降低' if delta >= 0 else '增加'} {abs(delta):.4f} years。")
    lines += ["", "B/C/D 的 training MAE 為 2.12–2.68 years，evaluation MAE 卻為 5.13–5.29 years，"
              "出現明顯的 training/evaluation gap，提示 overfitting 疑慮。加入更多 features 並未帶來同等幅度的 evaluation 改善。",
              "", "相較 A，B/C/D 在 60–69 與 70–79 的 MAE 較低，但 50–59 的 MAE 反而較高；"
              "80+ 的 MAE 仍約 11–12 years。整體 MAE 的改善沒有消除高估較年輕 subjects、低估較年長 subjects 的傾向。",
              "", "**B/C** 的 regional extraction 是 per-subject calculation，沒有使用 age selection 或 PCA；"
              "imputation 和 scaling 只 fit training data。**A/D** 仍使用 full-cohort age-informed "
              "voxel selection 與 PCA，因此繼承原本 leakage。B/C 的 training pipeline 雖沒有這項 leakage，"
              "但本次 evaluation set 已用於探索、比較 models，仍不是新的 independent confirmation。", "",
              "加入 features 也改變 RBF distance geometry 和實際 gamma；performance 差異不能直接解釋為"
              "某 feature 的 biological effect。Training/evaluation gap、age imbalance 與固定未調參的設定"
              "也需要一併考慮。", "", "### Reproduction and outputs", "",
              "```powershell", "python src/exploratory_regional_svr.py", "```", "",
              "必須先有 A 的 `outputs/exploratory_top20_pca_svr/`。新 outputs 存於 "
              "`outputs/exploratory_regional_svr/`：", "",
              "- `metrics.json`：共同設定、per-model metrics、實際 gamma、missing counts、package versions。",
              "- `regional_features.csv`：每位 subject 的 50 means、50 SDs 與 valid voxel counts（counts 僅供 QC）。",
              "- `predictions.csv`：同一批 subjects 的 split、actual age 與 A/B/C/D predictions。",
              "- `evaluation_by_age_group.csv`：各組 MAE、RMSE、R²、signed error。",
              "- `model_B.joblib`、`model_C.joblib`、`model_D.joblib`：包含 imputer/scaler/SVR 的 fitted pipelines。",
              "- `regional_svr_A.jpg`、`regional_svr_B.jpg`、`regional_svr_C.jpg`、`regional_svr_D.jpg`：四張獨立圖片；另複製到 `docs/figures/`。", "",
              "僅更新圖片與本節 report、不重新 training：`python src/exploratory_regional_svr.py --plot-only`。", "",
              "Outputs 含 subject-level information，沿用專案規則不納入 Git。", "",
              "Verification：regional extraction 的 2 個 tests 通過，涵蓋 zero/nonfinite exclusions、"
              "保留 >2、population SD、empty regions 與 per-subject/per-region independence。"
              "另獨立核對 subject alignment、原始 split、feature counts、saved-model predictions、"
              "training-only imputation/scaling、MAE/RMSE/R² 與文件圖檔一致性。", ""]
    path = PROJECT_DIR / "docs/exploratory_pca_svr.md"
    text = path.read_text(encoding="utf-8")
    existing = text.split(REPORT_MARKER)[0].rstrip()
    # Preserve later experiment reports when replotting this earlier section.
    later_marker = "<!-- pca-count-svr -->"
    suffix = "\n\n" + later_marker + text.split(later_marker, 1)[1] if later_marker in text else ""
    path.write_text(existing + "\n\n" + "\n".join(lines) + suffix, encoding="utf-8")


def run(args):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    prior = PROJECT_DIR / "outputs/exploratory_top20_pca_svr"
    original = read_rows(prior / "predictions.csv")
    cached = np.load(prior / "full_cohort_pca.npz", allow_pickle=False)
    root = PROJECT_DIR.parent
    _, _, labels, _, subjects, raw = read_subjects(
        root / "masked_wm_data_combined_mask", root / "paitient_age_only.csv",
        root / "JHU_ICMB_labels/JHU-ICBM-labels-2mm.nii.gz",
        root / "JHU_ICMB_labels/JHU-labels.xml", list(range(1, 51)))
    ids = [s["subject_id"] for s in subjects]
    ages = np.array([s["age_years"] for s in subjects])
    if ids != [r["subject_id"] for r in original] or ids != cached["subject_ids"].tolist():
        raise ValueError("Subject order differs from A; refusing to mix features and predictions")
    np.testing.assert_array_equal(ages, cached["ages"])
    np.testing.assert_array_equal(ages, [float(r["age_years"]) for r in original])
    groups = np.minimum((ages // 10).astype(int), 8)
    training, evaluation = train_test_split(np.arange(len(ages)), test_size=.2,
                                            random_state=42, stratify=groups)
    training_mask = np.zeros(len(ages), dtype=bool)
    training_mask[training] = True
    np.testing.assert_array_equal(training_mask, [r["split"] == "training" for r in original])
    means, sds, counts = regional_features(raw, labels)
    del raw
    print("Extracted 50 regional means and 50 population SDs per subject.", flush=True)
    mean_names = [f"JHU_{k:02d}_mean" for k in range(1, 51)]
    sd_names = [f"JHU_{k:02d}_sd" for k in range(1, 51)]
    feature_names = {"B": mean_names, "C": mean_names+sd_names,
                     "D": ["PC1", "PC2", "PC3"]+mean_names+sd_names}
    matrices = {"B": means, "C": np.column_stack([means, sds]),
                "D": np.column_stack([cached["scores"], means, sds])}
    predictions = {"A": np.array([float(r["predicted_age"]) for r in original])}
    results = {}
    old_model = joblib.load(prior / "svr_from_pc_scores.joblib")
    np.testing.assert_allclose(old_model.predict(cached["scores"]), predictions["A"])
    for name in "ABCD":
        if name == "A":
            gamma = old_model[-1]._gamma
            missing = 0
            n_features = 3
        else:
            x = matrices[name]
            if not np.isfinite(x[training]).any(axis=0).all():
                raise ValueError(f"{name}: entirely missing training feature")
            model = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(),
                                  SVR(kernel="rbf", C=10., epsilon=1., gamma="scale"))
            model.fit(x[training], ages[training])
            predictions[name] = model.predict(x)
            joblib.dump(model, out / f"model_{name}.joblib")
            gamma = model[-1]._gamma
            missing = int(np.isnan(x).sum())
            n_features = x.shape[1]
        p = predictions[name]
        fit = linregress(ages[evaluation], p[evaluation])
        by_age = []
        for group in sorted(set(groups)):
            idx = evaluation[groups[evaluation] == group]
            by_age.append(dict(age_group=f"{group*10}+" if group == 8 else f"{group*10}-{group*10+9}",
                               n=len(idx), **metrics(ages[idx], p[idx])))
        results[name] = dict(description=DESCRIPTIONS[name], n_features=n_features,
                             feature_names=["PC1", "PC2", "PC3"] if name == "A" else feature_names[name],
                             actual_gamma=float(gamma), missing_entries=missing,
                             training=metrics(ages[training], p[training]),
                             evaluation=metrics(ages[evaluation], p[evaluation]),
                             evaluation_ols=dict(slope=float(fit.slope), intercept=float(fit.intercept)),
                             by_age_group=by_age)
        print(name, json.dumps(results[name]["evaluation"]), flush=True)
    result = dict(subjects=len(ages), atlas_positions=len(labels),
                  split=dict(training_n=len(training), evaluation_n=len(evaluation), seed=42,
                             evaluation_fraction=.2, identical_to_A=True, training_order="original seed-42 split order"),
                  regional_features=dict(scope="all JHU 1-50 atlas positions, not selected top20 voxels",
                                         sd_ddof=0, zero_nonfinite="missing", values_above_2="retained",
                                         subjects_with_empty_regions=int(np.any(counts == 0, axis=1).sum()),
                                         regions_with_empty_observations=int(np.any(counts == 0, axis=0).sum())),
                  pipeline=dict(imputation="training-only per-feature mean", scaling="training-only StandardScaler",
                                kernel="rbf", C=10., epsilon_years=1., gamma="scale", tuning=False,
                                bias_correction=False, block_weighting=False),
                  interpretation="Exploratory reused evaluation set; A/D additionally inherit full-cohort selection/PCA leakage",
                  versions=dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                                nibabel=nibabel.__version__), experiments=results)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_rows(out / "predictions.csv", [dict(subject_id=ids[i], split=original[i]["split"],
               age_years=float(ages[i]), **{f"predicted_{name}":float(predictions[name][i]) for name in "ABCD"})
               for i in range(len(ages))])
    write_rows(out / "regional_features.csv", [dict(subject_id=ids[i],
               **{mean_names[k]:float(means[i, k]) for k in range(50)},
               **{sd_names[k]:float(sds[i, k]) for k in range(50)},
               **{f"JHU_{k+1:02d}_valid_n":int(counts[i, k]) for k in range(50)}) for i in range(len(ages))])
    write_rows(out / "evaluation_by_age_group.csv", [dict(experiment=name, **g)
               for name in "ABCD" for g in results[name]["by_age_group"]])
    comparison_plot(out, ages, evaluation, predictions, results)
    copy_figures(out)
    update_report(result)
    print("Updated docs/exploratory_pca_svr.md and four independent figures.", flush=True)


def copy_figures(out):
    import shutil
    for name in "ABCD":
        filename = f"regional_svr_{name}.jpg"
        shutil.copy2(out / filename, PROJECT_DIR / "docs/figures" / filename)


def replot_saved(out):
    result = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    rows = read_rows(out / "predictions.csv")
    ages = np.array([float(row["age_years"]) for row in rows])
    evaluation = np.array([i for i, row in enumerate(rows) if row["split"] == "evaluation"])
    predictions = {name:np.array([float(row[f"predicted_{name}"]) for row in rows]) for name in "ABCD"}
    comparison_plot(out, ages, evaluation, predictions, result["experiments"])
    copy_figures(out)
    update_report(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs/exploratory_regional_svr")
    parser.add_argument("--plot-only", action="store_true", help="Replot saved predictions without retraining")
    args = parser.parse_args()
    if args.plot_only:
        replot_saved(args.output_dir)
    else:
        run(args)
