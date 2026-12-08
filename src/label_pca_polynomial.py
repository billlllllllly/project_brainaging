"""Degree-2/3 ordinary least squares on exactly the saved regional SVR PCs."""
import argparse
import hashlib
import json
from math import comb
from pathlib import Path
import shutil

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

from exploratory_pca_svr import metrics, write_rows
from label_pca_svr import read_rows
from voxel_histograms import PROJECT_DIR


def make_model(degree):
    if degree not in (2, 3):
        raise ValueError("This experiment only supports degrees 2 and 3")
    return make_pipeline(StandardScaler(),
                         PolynomialFeatures(degree=degree, include_bias=False),
                         LinearRegression())


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_input(source, region, original):
    label = region["label_id"]
    with np.load(source / f"label_{label:02d}/pca.npz", allow_pickle=False) as data:
        scores, ages, ids, train, evaluation = [data[k].copy() for k in
            ("scores", "ages", "subject_ids", "training_indices", "evaluation_indices")]
    np.testing.assert_array_equal(ids, [r["subject_id"] for r in original])
    np.testing.assert_array_equal(ages, [float(r["age_years"]) for r in original])
    assert len(set(ids)) == len(ids)
    assert sorted([*train, *evaluation]) == list(range(len(ids)))
    for name, indices in (("training", train), ("evaluation", evaluation)):
        assert all(original[i]["split"] == name for i in indices)
    assert scores.shape == (len(ids), region["n_components"])
    assert np.isfinite(scores).all()
    return scores, ages, train, evaluation


def verify(out, source):
    result = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    original = read_rows(source / "predictions.csv")
    rows = read_rows(out / "predictions.csv")
    assert len(rows) == len(original)
    for key in ("subject_id", "age_years", "split"):
        assert [r[key] for r in rows] == [r[key] for r in original]
    assert (out / "split.csv").read_bytes() == (source / "split.csv").read_bytes()
    summaries = read_rows(out / "region_metrics.csv")
    groups = read_rows(out / "evaluation_by_age_group.csv")
    assert len(result["regions"]) == len(summaries) == 100
    assert {(r["label_id"], r["degree"]) for r in result["regions"]} == {(l, d) for l in range(1, 51) for d in (2, 3)}
    for r, summary in zip(result["regions"], summaries):
        label, degree = r["label_id"], r["degree"]
        path = source / f"label_{label:02d}/pca.npz"
        assert sha256(path) == result["input_sha256"][str(label)]
        scores, ages, train, evaluation = load_input(source, r, original)
        model = joblib.load(out / f"label_{label:02d}/degree_{degree}.joblib")
        predicted = np.array([float(row[f"predicted_label_{label:02d}_degree_{degree}"]) for row in rows])
        with threadpool_limits(limits=4):
            np.testing.assert_allclose(model.predict(scores), predicted, atol=1e-9)
        np.testing.assert_allclose(model[0].mean_, scores[train].mean(0), atol=1e-12)
        np.testing.assert_allclose(model[0].var_, scores[train].var(0), atol=1e-12)
        assert model[1].n_output_features_ == comb(scores.shape[1]+degree, degree)-1 == r["n_polynomial_features"]
        for name, indices in (("training", train), ("evaluation", evaluation)):
            actual, pred = ages[indices], predicted[indices]
            error = pred-actual
            manual = dict(mae_years=float(np.abs(error).mean()),
                          rmse_years=float(np.sqrt(np.mean(error**2))),
                          r2=float(1-np.sum(error**2)/np.sum((actual-actual.mean())**2)),
                          mean_error_years=float(error.mean()))
            for key, value in manual.items():
                np.testing.assert_allclose(value, r[name][key], atol=1e-10)
                np.testing.assert_allclose(value, float(summary[f"{name}_{key}"]), atol=1e-10)
        selected = [g for g in groups if int(g["label_id"]) == label and int(g["degree"]) == degree]
        assert sum(int(g["n"]) for g in selected) == len(evaluation)
        for group in selected:
            indices = evaluation[np.minimum((ages[evaluation]//10)*10, 80) == int(group["age_group"][:2])]
            assert len(indices) == int(group["n"])
            for key, value in metrics(ages[indices], predicted[indices]).items():
                if value is not None:
                    np.testing.assert_allclose(value, float(group[key]), atol=1e-10)
    checks = dict(models_verified=100, subjects_verified=len(rows),
                  checks=["exact saved PCA input hashes", "subject and split order", "training-only PC scaling",
                          "polynomial feature counts", "saved model predictions", "independent metrics", "age-group metrics"])
    (out / "verification.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks), flush=True)


def render(out, result):
    figures = PROJECT_DIR / "docs/figures/label_pca_polynomial"
    figures.mkdir(parents=True, exist_ok=True)
    records = result["regions"]
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    labels = np.arange(1, 51)
    for degree, color in ((2, "tab:blue"), (3, "tab:orange")):
        items = [r for r in records if r["degree"] == degree]
        for ax, split in zip(axes, ("evaluation", "training")):
            ax.plot(labels, [r[split]["mae_years"] for r in items], ".-", color=color, label=f"Degree {degree}")
    for ax, split in zip(axes, ("evaluation", "training")):
        ax.plot(labels, [r["svr_evaluation_mae"] for r in records if r["degree"] == 2] if split == "evaluation"
                else result["svr_training_mae"], ".--", color="tab:green", label="RBF SVR")
        ax.set(ylabel=f"{split.capitalize()} MAE (years)")
        ax.legend()
        ax.grid(alpha=.2)
    axes[0].axhline(result["baseline_evaluation"]["mae_years"], color="gray", ls=":", label="Median baseline")
    axes[0].legend()
    axes[0].set_title("相同 regional PC input：二階／三階多項式 OLS 與 SVR")
    axes[1].set(xlabel="JHU label", xticks=labels)
    axes[1].tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(figures / "comparison.jpg", dpi=150)
    plt.close(fig)
    rows = read_rows(out / "predictions.csv")
    mask = np.array([r["split"] == "evaluation" for r in rows])
    actual = np.array([float(r["age_years"]) for r in rows])[mask]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    low, high = actual.min()-3, actual.max()+3
    for degree, ax in zip((2, 3), axes):
        best = min((r for r in records if r["degree"] == degree), key=lambda r:r["evaluation"]["mae_years"])
        predicted = np.array([float(r[f'predicted_label_{best["label_id"]:02d}_degree_{degree}']) for r in rows])[mask]
        low, high = min(low, predicted.min()-3), max(high, predicted.max()+3)
        ax.scatter(actual, predicted, s=17, alpha=.6)
        ax.set(title=f'{degree} 階：Label {best["label_id"]} {best["name_zh"]}\nMAE={best["evaluation"]["mae_years"]:.3f}; R²={best["evaluation"]["r2"]:.3f}',
               xlabel="Chronological age (years)", ylabel="Predicted age (years)")
    for ax in axes:
        ax.plot([low, high], [low, high], "k--")
        ax.set(xlim=(low, high), ylim=(low, high))
    fig.tight_layout()
    fig.savefig(figures / "best_predictions.jpg", dpi=150)
    plt.close(fig)
    lines = ["# 相同 label PC 輸入：二階與三階多項式迴歸", "",
             "沿用 [label PCA/SVR](label_pca_svr.md) 的 50 個 label，各自建立一個二階與一個三階模型，共 100 個模型。直接讀取已保存的 `pca.npz` scores，不重算或重選 PC；每個輸入檔保存 SHA-256 供核對。",
             "", f'同一批 {result["subjects"]} 人；training={result["training_n"]}、evaluation={result["evaluation_n"]}，保留原 split 及 training row order。', "",
             "PC 數仍是各區 training 累計解釋變異首次達 50% 的最少數目。補值、voxel scaling、PCA 與 PC StandardScaler 均只由 training 估計。", "",
             "做法：`StandardScaler → PolynomialFeatures(include_bias=False) → LinearRegression(fit_intercept=True)`。這裡使用普通最小平方法（OLS），無正則化、調參、target scaling、bias correction 或預測截斷。", "",
             "- 二階：截距、所有 PC 一次項、平方項及兩兩交互項，例如 `b0 + b1*z1 + b2*z2 + b11*z1² + b12*z1*z2 + b22*z2²`。",
             "- 三階：保留上述項目，再加入所有總次數為 3 的項，例如 `z1³`、`z1²*z2`、`z1*z2*z3`。",
             "- k 個 PC 展開至 d 階的特徵數為 `C(k+d,d)-1`，另有一個截距；不是每個 PC 各自獨立擬合再平均。",
             "- 項數超過訓練樣本時，係數無法唯一辨識；採 sklearn dense least-squares 的最小範數解。表中列出項數與擬合矩陣的數值 rank（不含截距），此時 training 誤差近零不代表泛化良好。", "",
             "![模型比較](figures/label_pca_polynomial/comparison.jpg)", "",
             "![各階最佳區域的 evaluation 預測](figures/label_pca_polynomial/best_predictions.jpg)", "",
             "下表各模型的最佳區域依同一 evaluation split 探索選出，不能視為獨立驗證。MAE、RMSE 單位為年；R² 可為負。", "",
             "| 模型 | 最佳 label | 區域 | Training MAE | Evaluation MAE | RMSE | R² |", "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for degree in (2, 3):
        best = min((r for r in records if r["degree"] == degree), key=lambda r:r["evaluation"]["mae_years"])
        lines.append(f'| {degree} 階 | {best["label_id"]} | {best["name_zh"]} | {best["training"]["mae_years"]:.4f} | {best["evaluation"]["mae_years"]:.4f} | {best["evaluation"]["rmse_years"]:.4f} | {best["evaluation"]["r2"]:.4f} |')
    best = result["best_svr"]
    lines.append(f'| RBF SVR | {best["label_id"]} | {best["name_zh"]} | {best["training"]["mae_years"]:.4f} | {best["evaluation"]["mae_years"]:.4f} | {best["evaluation"]["rmse_years"]:.4f} | {best["evaluation"]["r2"]:.4f} |')
    lines += ["", f'Training median baseline={result["baseline_age"]:g} 歲；evaluation MAE={result["baseline_evaluation"]["mae_years"]:.4f} 年。', ""]
    for degree in (2, 3):
        items = [r for r in records if r["degree"] == degree]
        wins = sum(r["evaluation"]["mae_years"] < r["svr_evaluation_mae"] for r in items)
        lines += [f'{degree} 階：{wins}/50 個區域的 evaluation MAE 低於相同區域 SVR；{sum(r["underdetermined"] for r in items)}/50 個區域的特徵數加截距超過 training 人數。', ""]
    lines += ["各 label 依 ID 排列；同區域應直接比較 SVR 與兩種階數。以下特徵數不含截距。", "",
              "| Label | 區域 | PCs | SVR eval MAE | 階數 | 特徵數 | rank | Train MAE | Eval MAE | RMSE | R² |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in records:
        lines.append(f'| {r["label_id"]} | {r["name_zh"]} | {r["n_components"]} | {r["svr_evaluation_mae"]:.4f} | {r["degree"]} | {r["n_polynomial_features"]} | {r["design_rank"]} | {r["training"]["mae_years"]:.4f} | {r["evaluation"]["mae_years"]:.4f} | {r["evaluation"]["rmse_years"]:.4f} | {r["evaluation"]["r2"]:.4f} |')
    lines += ["", "evaluation 已在先前實驗多次使用，此次亦未做新 holdout 或 nested CV；結果屬探索比較。較高階及較多 PC 容易過擬合，不可只看 training 誤差或選出的最佳區域。", "",
              "重現（於專案根目錄）：", "", "```powershell", "python src/label_pca_polynomial.py", "python src/label_pca_polynomial.py --verify-only", "```", "",
              "輸出：`outputs/label_pca_polynomial/` 的 metrics.json、region_metrics.csv、predictions.csv、evaluation_by_age_group.csv、split.csv、verification.json 與每區的 degree_2.joblib／degree_3.joblib。每個 joblib 包含 training PC scaler、展開器與迴歸模型；使用原始 voxel 預測時須先套用來源 pca.npz 的固定前處理與 PCA。subject-level 輸出依專案規則不納入 Git。"]
    (PROJECT_DIR / "docs/label_pca_polynomial.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(source, out):
    original = read_rows(source / "predictions.csv")
    prior = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    assert [r["label_id"] for r in prior["regions"]] == list(range(1, 51))
    out.mkdir(parents=True, exist_ok=True)
    rows = [{key:r[key] for key in ("subject_id", "split", "age_years")} for r in original]
    shutil.copy2(source / "split.csv", out / "split.csv")
    result = dict(source=str(source.resolve()), subjects=len(rows), training_n=prior["split"]["training_n"],
                  evaluation_n=prior["split"]["evaluation_n"], baseline_age=prior["baseline_age"],
                  baseline_evaluation=prior["baseline_evaluation"], degrees=[2, 3],
                  settings=dict(regression="ordinary least squares", interactions=True, regularization=False,
                                tuning=False, pc_scaling="training-only StandardScaler", include_bias=False,
                                fit_intercept=True, input="exact saved regional PCA scores"),
                  versions=dict(numpy=np.__version__, sklearn=sklearn.__version__), input_sha256={}, regions=[],
                  best_svr=min(prior["regions"], key=lambda r:r["evaluation"]["mae_years"]),
                  svr_training_mae=[r["training"]["mae_years"] for r in prior["regions"]])
    summaries, grouped = [], []
    for region in prior["regions"]:
        label = region["label_id"]
        scores, ages, train, evaluation = load_input(source, region, original)
        assert (len(train), len(evaluation)) == (result["training_n"], result["evaluation_n"])
        result["input_sha256"][str(label)] = sha256(source / f"label_{label:02d}/pca.npz")
        folder = out / f"label_{label:02d}"
        folder.mkdir(exist_ok=True)
        for degree in (2, 3):
            with threadpool_limits(limits=4):
                model = make_model(degree).fit(scores[train], ages[train])
                predicted = model.predict(scores)
            assert np.isfinite(predicted).all()
            joblib.dump(model, folder / f"degree_{degree}.joblib")
            n_features = model[1].n_output_features_
            record = dict(label_id=label, name_zh=region["name_zh"], n_components=scores.shape[1], degree=degree,
                          n_polynomial_features=n_features, design_rank=int(model[-1].rank_),
                          underdetermined=n_features+1 > len(train),
                          training=metrics(ages[train], predicted[train]), evaluation=metrics(ages[evaluation], predicted[evaluation]),
                          svr_evaluation_mae=region["evaluation"]["mae_years"])
            result["regions"].append(record)
            summaries.append({**{key:value for key, value in record.items() if key not in ("training", "evaluation")},
                              **{f"{split}_{key}":value for split in ("training", "evaluation") for key, value in record[split].items()}})
            for i, row in enumerate(rows):
                row[f"predicted_label_{label:02d}_degree_{degree}"] = float(predicted[i])
            for decade in sorted(set(np.minimum((ages[evaluation]//10)*10, 80).astype(int))):
                index = evaluation[np.minimum((ages[evaluation]//10)*10, 80) == decade]
                grouped.append(dict(label_id=label, degree=degree, age_group=f"{decade}+" if decade == 80 else f"{decade}-{decade+9}",
                                    n=len(index), **metrics(ages[index], predicted[index])))
            print(f'label={label:02d} degree={degree} features={n_features} train_MAE={record["training"]["mae_years"]:.4f} eval_MAE={record["evaluation"]["mae_years"]:.4f}', flush=True)
    (out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, data in (("predictions", rows), ("region_metrics", summaries), ("evaluation_by_age_group", grouped)):
        write_rows(out / f"{name}.csv", data)
    verify(out, source)
    render(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=PROJECT_DIR / "outputs/label_pca_svr")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs/label_pca_polynomial")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.source_dir.resolve() == args.output_dir.resolve():
        parser.error("Output directory must differ from the source SVR directory")
    if args.verify_only:
        verify(args.output_dir, args.source_dir)
    elif args.plot_only:
        render(args.output_dir, json.loads((args.output_dir / "metrics.json").read_text(encoding="utf-8")))
    else:
        run(args.source_dir, args.output_dir)
