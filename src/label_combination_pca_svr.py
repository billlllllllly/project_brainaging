"""Cumulative top-2 through top-11 regional PCA-score concatenation + SVR."""
import argparse
import hashlib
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from exploratory_pca_svr import metrics, write_rows
from label_pca_svr import read_rows
from voxel_histograms import PROJECT_DIR


ORDER = [4, 39, 5, 36, 3, 19, 6, 27, 29, 50, 21]
DEFAULT_SOURCE = PROJECT_DIR / "outputs/label_pca_svr"
DEFAULT_OUTPUT = PROJECT_DIR / "outputs/label_combination_pca_svr"
FIGURES = PROJECT_DIR / "docs/figures/label_combination_pca_svr"
LIMITATION = (
    "Exploratory: labels were ranked using the previously inspected evaluation "
    "MAE, and the best combination is selected on that same evaluation split. "
    "PCA, PC scaling and SVR fitting use training rows only; evaluation is not "
    "independent confirmation of region/combination selection."
)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_source(source):
    """Validate alignment and each regional 50% cutoff before concatenation."""
    result = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    ranked = sorted(result["regions"], key=lambda r: r["evaluation"]["mae_years"])
    if [r["label_id"] for r in ranked[:11]] != ORDER:
        raise ValueError("Source ranking differs from the agreed label order")
    if result["settings"]["cumulative_variance_target"] != .5:
        raise ValueError("Source must use regional 50%-variance PCA")
    rows = read_rows(source / "predictions.csv")
    split_rows = read_rows(source / "split.csv")
    ids = np.array([r["subject_id"] for r in rows])
    ages = np.array([float(r["age_years"]) for r in rows])
    assert len(set(ids)) == len(ids) == result["subjects"]
    blocks, reference = [], None
    for record in ranked[:11]:
        label = record["label_id"]
        with np.load(source / f"label_{label:02d}/pca.npz", allow_pickle=False) as pca:
            np.testing.assert_array_equal(pca["subject_ids"], ids)
            np.testing.assert_array_equal(pca["ages"], ages)
            train, evaluation = pca["training_indices"], pca["evaluation_indices"]
            assert not set(train) & set(evaluation)
            assert sorted([*train, *evaluation]) == list(range(len(ids)))
            if reference is None:
                reference = train.copy(), evaluation.copy()
            for index, expected in zip((train, evaluation), reference):
                np.testing.assert_array_equal(index, expected)
            for name, index in (("training", train), ("evaluation", evaluation)):
                assert all(rows[i]["split"] == name for i in index)
                ordered = [r for r in split_rows if r["split"] == name]
                assert [r["subject_id"] for r in ordered] == ids[index].tolist()
                assert [int(r["order_within_split"]) for r in ordered] == list(range(len(index)))
            scores = pca["scores"].copy()
            k = record["n_components"]
            spectrum = pca["explained_variance_ratio"]
            cumulative = np.cumsum(spectrum)
            assert scores.shape == (len(ids), k) and np.isfinite(scores).all()
            assert cumulative[k-1] >= .5 and (k == 1 or cumulative[k-2] < .5)
            np.testing.assert_allclose(cumulative[k-1], record["cumulative_explained_variance"], atol=1e-12)
            np.testing.assert_allclose(scores[train].mean(0), 0., atol=1e-10)
            np.testing.assert_allclose(pca["weights"] @ pca["weights"].T, np.eye(k), atol=1e-10)
            blocks.append(scores)
    assert len(reference[0]) == result["split"]["training_n"]
    assert len(reference[1]) == result["split"]["evaluation_n"]
    return result, ranked[:11], blocks, ids, ages, *reference


def source_hashes(source):
    names = ["metrics.json", "predictions.csv", "split.csv"]
    names += [f"label_{label:02d}/pca.npz" for label in ORDER]
    return {name: sha256(source / name) for name in names}


def run(source, out):
    if source.resolve() == out.resolve():
        raise ValueError("Output must differ from the source directory")
    prior, ranked, blocks, ids, ages, train, evaluation = load_source(source)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / "split.csv", out / "split.csv")
    rows = [dict(subject_id=str(sid), age_years=float(age),
                 split="training" if i in set(train) else "evaluation")
            for i, (sid, age) in enumerate(zip(ids, ages))]
    result = dict(subjects=len(ids), split=prior["split"], label_order=ORDER,
                  source_directory=str(source.resolve()), source_sha256=source_hashes(source),
                  source_versions=prior["versions"],
                  versions=dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
                  settings=dict(regional_pca="reuse original training-only minimum PCs reaching 50% variance",
                                combination="concatenate regional PC scores; no second PCA; no region weighting",
                                pc_scaling="training-only StandardScaler per PC", kernel="rbf", C=10.,
                                epsilon_years=1., gamma="scale", tuning=False),
                  interpretation=LIMITATION, baseline_age=prior["baseline_age"],
                  baseline_evaluation=prior["baseline_evaluation"],
                  single_label_4=ranked[0], regions=ranked, combinations=[])
    summaries, grouped = [], []
    age_groups = np.minimum((ages//10).astype(int), 8)
    for n in range(2, 12):
        scores = np.concatenate(blocks[:n], axis=1)
        model = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10., epsilon=1., gamma="scale"))
        with threadpool_limits(limits=4):
            model.fit(scores[train], ages[train])
            prediction = model.predict(scores)
        name = f"top_{n:02d}"
        folder = out / name
        folder.mkdir(exist_ok=True)
        joblib.dump(model, folder / "svr.joblib")
        offsets = np.cumsum([0] + [b.shape[1] for b in blocks[:n]])
        np.savez_compressed(folder / "features.npz", scores=scores, labels=np.array(ORDER[:n]),
                            pc_offsets=offsets, subject_ids=ids, ages=ages,
                            training_indices=train, evaluation_indices=evaluation)
        fit = scipy.stats.linregress(ages[evaluation], prediction[evaluation])
        record = dict(combination=name, n_regions=n, labels=ORDER[:n], n_components=scores.shape[1],
                      region_pc_counts=[b.shape[1] for b in blocks[:n]],
                      actual_gamma=float(model[-1]._gamma),
                      training=metrics(ages[train], prediction[train]),
                      evaluation=metrics(ages[evaluation], prediction[evaluation]),
                      evaluation_ols=dict(slope=float(fit.slope), intercept=float(fit.intercept)))
        record["mae_improvement_vs_label4"] = ranked[0]["evaluation"]["mae_years"]-record["evaluation"]["mae_years"]
        result["combinations"].append(record)
        summaries.append(dict(combination=name, n_regions=n, labels="+".join(map(str, ORDER[:n])),
                              n_components=scores.shape[1], actual_gamma=record["actual_gamma"],
                              mae_improvement_vs_label4=record["mae_improvement_vs_label4"],
                              **{f"{part}_{key}": value for part in ("training", "evaluation")
                                 for key, value in record[part].items()}))
        for group in sorted(set(age_groups)):
            index = evaluation[age_groups[evaluation] == group]
            grouped.append(dict(combination=name, age_group=f"{group*10}+" if group == 8 else f"{group*10}-{group*10+9}",
                                n=len(index), **metrics(ages[index], prediction[index])))
        for i, row in enumerate(rows):
            row[f"predicted_{name}"] = float(prediction[i])
        print(f'{name}: labels={record["labels"]}, PCs={scores.shape[1]}, evaluation MAE={record["evaluation"]["mae_years"]:.4f}', flush=True)
    write_rows(out / "combination_metrics.csv", summaries)
    write_rows(out / "evaluation_by_age_group.csv", grouped)
    write_rows(out / "predictions.csv", rows)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    render(out, result, rows)
    verify_saved(out, source)


def verify_saved(out, source):
    """Reconstruct features from source PCA, reload models and recompute errors."""
    result = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    _, ranked, blocks, ids, ages, train, evaluation = load_source(source)
    assert result["source_sha256"] == source_hashes(source)
    assert (out / "split.csv").read_bytes() == (source / "split.csv").read_bytes()
    rows = read_rows(out / "predictions.csv")
    np.testing.assert_array_equal([r["subject_id"] for r in rows], ids)
    np.testing.assert_array_equal([float(r["age_years"]) for r in rows], ages)
    for part, index in (("training", train), ("evaluation", evaluation)):
        assert all(rows[i]["split"] == part for i in index)
    summaries = read_rows(out / "combination_metrics.csv")
    grouped = read_rows(out / "evaluation_by_age_group.csv")
    assert len(result["combinations"]) == len(summaries) == 10
    assert [r["n_regions"] for r in result["combinations"]] == list(range(2, 12))
    for record, summary in zip(result["combinations"], summaries):
        n, name = record["n_regions"], record["combination"]
        expected = np.concatenate(blocks[:n], axis=1)
        assert record["labels"] == ORDER[:n]
        assert record["n_components"] == expected.shape[1] == sum(record["region_pc_counts"])
        assert summary["combination"] == name and int(summary["n_regions"]) == n
        assert summary["labels"] == "+".join(map(str, ORDER[:n]))
        assert int(summary["n_components"]) == expected.shape[1]
        with np.load(out / name / "features.npz", allow_pickle=False) as features:
            for key, value in dict(scores=expected, labels=ORDER[:n], subject_ids=ids, ages=ages,
                                   training_indices=train, evaluation_indices=evaluation,
                                   pc_offsets=np.cumsum([0]+[b.shape[1] for b in blocks[:n]])).items():
                np.testing.assert_array_equal(features[key], value)
        model = joblib.load(out / name / "svr.joblib")
        np.testing.assert_allclose(model[0].mean_, expected[train].mean(0), atol=1e-12)
        np.testing.assert_allclose(model[0].var_, expected[train].var(0), atol=1e-12)
        assert model[-1].get_params()["C"] == 10. and model[-1].epsilon == 1.
        assert model[-1].kernel == "rbf" and model[-1].gamma == "scale"
        np.testing.assert_allclose(model[-1]._gamma, 1/expected.shape[1], atol=1e-12)
        prediction = np.array([float(r[f"predicted_{name}"]) for r in rows])
        np.testing.assert_allclose(model.predict(expected), prediction, atol=1e-10)
        for part, index in (("training", train), ("evaluation", evaluation)):
            error = prediction[index]-ages[index]
            manual = dict(mae_years=float(np.abs(error).mean()), rmse_years=float(np.sqrt(np.mean(error**2))),
                          r2=float(1-np.sum(error**2)/np.sum((ages[index]-ages[index].mean())**2)),
                          mean_error_years=float(error.mean()))
            for key, value in manual.items():
                np.testing.assert_allclose(value, record[part][key], atol=1e-12)
                np.testing.assert_allclose(value, float(summary[f"{part}_{key}"]), atol=1e-12)
        np.testing.assert_allclose(record["mae_improvement_vs_label4"],
                                   ranked[0]["evaluation"]["mae_years"]-record["evaluation"]["mae_years"], atol=1e-12)
        groups = [g for g in grouped if g["combination"] == name]
        assert len(groups) == len(set(np.minimum((ages//10).astype(int), 8)))
        for group in groups:
            decade = int(group["age_group"][:2])
            index = evaluation[np.minimum((ages[evaluation]//10)*10, 80) == decade]
            assert len(index) == int(group["n"])
            for key, value in metrics(ages[index], prediction[index]).items():
                np.testing.assert_allclose(value, float(group[key]), atol=1e-12)
        assert (out / f"{name}_svr.jpg").read_bytes() == (FIGURES / f"{name}_svr.jpg").read_bytes()
    assert (out / "combination_comparison.jpg").read_bytes() == (FIGURES / "combination_comparison.jpg").read_bytes()
    verification = dict(combinations_verified=10, regional_pcas_verified=11, subjects_verified=len(ids),
                        checks=["source SHA256", "subject/split alignment", "regional minimum 50% PC cutoff",
                                "exact feature concatenation and offsets", "training-only PC scaler", "SVR settings and gamma",
                                "saved model predictions", "independent arithmetic metrics", "age-group metrics", "figure copies"])
    (out / "verification.json").write_text(json.dumps(verification, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(verification), flush=True)


def render(out, result, rows):
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    FIGURES.mkdir(parents=True, exist_ok=True)
    combos = result["combinations"]
    x = [r["n_regions"] for r in combos]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, [r["evaluation"]["mae_years"] for r in combos], "o-", label="Combined evaluation MAE")
    ax.plot(x, [r["training"]["mae_years"] for r in combos], "o--", label="Combined training MAE")
    ax.axhline(result["single_label_4"]["evaluation"]["mae_years"], color="tab:red", ls="--", label="Label 4 evaluation MAE")
    ax.axhline(result["baseline_evaluation"]["mae_years"], color="gray", ls=":", label="Training-median baseline")
    ax.set(xticks=x, xlabel="Number of top-ranked regions", ylabel="MAE (years)",
           title="各區域各自 PCA ≥50% → PC scores 串接 → SVR")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "combination_comparison.jpg", dpi=150)
    plt.close(fig)
    shutil.copy2(out / "combination_comparison.jpg", FIGURES / "combination_comparison.jpg")
    actual = np.array([float(r["age_years"]) for r in rows])
    evaluation = np.array([r["split"] == "evaluation" for r in rows])
    age = actual[evaluation]
    low, high = actual.min()-2, actual.max()+2
    all_errors = np.concatenate([np.array([float(row[f'predicted_{r["combination"]}']) for row in rows])[evaluation]-age for r in combos])
    limits = (min(-2, all_errors.min()-1), max(2, all_errors.max()+1))
    for r in combos:
        name = r["combination"]
        prediction = np.array([float(row[f"predicted_{name}"]) for row in rows])[evaluation]
        fig, (ax, residual) = plt.subplots(1, 2, figsize=(11, 5))
        ax.scatter(age, prediction, s=16, alpha=.6)
        ax.plot([low, high], [low, high], "k--", label="y = x")
        fit = r["evaluation_ols"]
        line = np.array([age.min(), age.max()])
        ax.plot(line, fit["intercept"]+fit["slope"]*line, color="tab:red", label=f'OLS y={fit["slope"]:.3f}x{fit["intercept"]:+.2f}')
        ax.axhline(result["baseline_age"], color="gray", ls=":", label="Median baseline")
        ax.set(xlabel="Chronological age (years)", ylabel="Predicted age (years)", xlim=(low, high), ylim=(low, high),
               title=f'MAE={r["evaluation"]["mae_years"]:.3f}; R²={r["evaluation"]["r2"]:.3f}')
        ax.legend(fontsize=8)
        residual.scatter(age, prediction-age, s=16, alpha=.6)
        residual.axhline(0, color="black", ls="--")
        residual.set(xlabel="Chronological age (years)", ylabel="Predicted − actual age (years)", xlim=(low, high), ylim=limits)
        fig.suptitle(f'Top {r["n_regions"]} regions: {" + ".join(map(str, r["labels"]))}\nRegional PCA ≥50% each; concatenated {r["n_components"]} PCs')
        fig.tight_layout()
        fig.savefig(out / f"{name}_svr.jpg", dpi=140)
        plt.close(fig)
        shutil.copy2(out / f"{name}_svr.jpg", FIGURES / f"{name}_svr.jpg")
    write_report(result)


def write_report(result):
    best = min(result["combinations"], key=lambda r: r["evaluation"]["mae_years"])
    single = result["single_label_4"]["evaluation"]["mae_years"]
    lines = ["# 前 2～11 名區域組合：各區 PCA 50% 與整合 SVR", "",
             f'共完成 10 組累加組合。Evaluation MAE 最低為前 {best["n_regions"]} 名組合：**{best["evaluation"]["mae_years"]:.4f} 年**，RMSE={best["evaluation"]["rmse_years"]:.4f} 年，R²={best["evaluation"]["r2"]:.4f}。', "",
             f'相較單區域 Label 4 的 MAE={single:.4f} 年，降低 {single-best["evaluation"]["mae_years"]:.4f} 年（{(single-best["evaluation"]["mae_years"])/single:.2%}）。此比較屬同一 evaluation split 上的探索結果。', "",
             "![組合比較](figures/label_combination_pca_svr/combination_comparison.jpg)", "",
             "## 組合結果", "", "依原單區域 evaluation MAE 排名依序加入，每列為一個獨立訓練的 SVR；MAE/RMSE 單位為年。", "",
             "| 區域數 | Labels | 總 PCs | Training MAE | Evaluation MAE | RMSE | R² | MAE 降低（相對 Label 4） |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in result["combinations"]:
        lines.append(f'| [{r["n_regions"]}](figures/label_combination_pca_svr/{r["combination"]}_svr.jpg) | {"+".join(map(str, r["labels"]))} | {r["n_components"]} | {r["training"]["mae_years"]:.4f} | {r["evaluation"]["mae_years"]:.4f} | {r["evaluation"]["rmse_years"]:.4f} | {r["evaluation"]["r2"]:.4f} | {r["mae_improvement_vs_label4"]:.4f} |')
    lines += ["", "## 各區域 PCA 與模型設定", "",
              "各區域沿用[原單區域實驗](label_pca_svr.md)已保存的 training-only PCA；每區保留累計解釋變異首次 ≥50% 的最少 PC 數，再按下列順序串接 scores。不是取 PC 數的一半，也不把各區 voxel 合起來重新 PCA。", "",
              "| 排名 | Label | 區域 | PCs | 累計解釋變異 |", "| ---: | ---: | --- | ---: | ---: |"]
    for i, r in enumerate(result["regions"], 1):
        lines.append(f'| {i} | {r["label_id"]} | {r["name_zh"]} | {r["n_components"]} | {r["cumulative_explained_variance"]:.2%} |')
    lines += ["", f'- 相同 {result["subjects"]} 人、{result["split"]["training_n"]} training／{result["split"]["evaluation_n"]} evaluation，保留原 split 及 training row order。',
              "- 各區補值、可用 voxel 判定、sample-SD 標準化及 exact SVD PCA 均由 training 估計；evaluation 僅套用固定參數。沒有新增 voxel 篩選。",
              '- 串接後每個 PC 再以 training-only StandardScaler 標準化；RBF SVR、C=10、epsilon=1 年、gamma="scale"；無調參、第二次 PCA、target scaling、區域權重或 bias correction。',
              '- 各區沒有額外等權處理；PC 較多的區域提供較多個標準化特徵。gamma 隨總 PC 數改變，實際值保存在 CSV/JSON。',
              f'- Training median baseline={result["baseline_age"]:g} 歲，evaluation MAE={result["baseline_evaluation"]["mae_years"]:.4f} 年。',
              "- 各組預測與 residual 圖使用相同座標範圍。紅色 OLS 線僅供描述，未用於校正。各年齡組指標及樣本數見 `evaluation_by_age_group.csv`。", "",
              "## 解讀限制", "",
              "區域加入順序來自同一 evaluation split 的單區域 MAE，且最佳組合也由這 10 組的 evaluation 結果選出。因此，即使 PCA、標準化及 SVR 都只用 training 擬合，這些誤差仍可能偏樂觀，不能視為獨立泛化驗證。若要確認最佳組合，需要另外未參與選區／選組合的資料，或將選區與組合選擇放進 nested cross-validation。", "",
              "## 重現與驗證", "", "從專案根目錄執行；需先存在 `outputs/label_pca_svr/` 的原單區域輸出。", "", "```powershell",
              "python src/label_combination_pca_svr.py", "python src/label_combination_pca_svr.py --verify-only", "python src/label_combination_pca_svr.py --plot-only", "```", "",
              "完整輸出：`outputs/label_combination_pca_svr/`。包含 `metrics.json`、`combination_metrics.csv`、`predictions.csv`、`evaluation_by_age_group.csv`、`split.csv`、`verification.json` 與每組 `features.npz`／`svr.joblib`。原區域 PCA 參數仍位於來源的 `label_XX/pca.npz`；JSON 保存來源路徑及 SHA256 以追溯，預測新資料需先套用來源各區 PCA，再按 labels／pc_offsets 串接並套用該組模型。", "",
              "驗證涵蓋 11 區 PCA 的最少 50% 門檻、受試者與 split 順序、來源 SHA256、10 組特徵串接與 PC offsets、training-only PC scaler、SVR 參數與 gamma、saved model predictions、獨立算術重算 MAE/RMSE/R²/mean error、年齡組指標及圖片副本。Subject-level outputs 沿用專案規則不納入 Git。"]
    (PROJECT_DIR / "docs/label_combination_pca_svr.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plot-only", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify_saved(args.output_dir, args.source_dir)
    elif args.plot_only:
        render(args.output_dir, json.loads((args.output_dir / "metrics.json").read_text(encoding="utf-8")),
               read_rows(args.output_dir / "predictions.csv"))
    else:
        run(args.source_dir, args.output_dir)
