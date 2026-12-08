"""Compare per-tract LASSO voxel selection and PCA for age SVR."""
import argparse
import csv
import json
from pathlib import Path
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg
from sklearn.linear_model import lasso_path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "outputs/coupling_dashboard_rebuilt"
DEFAULT_OUT = ROOT / "outputs/exploratory_lasso_label_svr"
DOC = ROOT / "docs/exploratory_lasso_svr.md"
FIG = ROOT / "docs/figures/lasso_svr"


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def metrics(y, pred):
    err = pred-y
    return {"mae_years": float(np.mean(np.abs(err))), "rmse_years": float(np.sqrt(np.mean(err**2))),
            "r2": float(1-np.sum(err**2)/np.sum((y-y.mean())**2)), "mean_error_years": float(np.mean(err))}


def preprocess(train, all_values):
    valid = np.isfinite(train) & (train != 0)
    count = valid.sum(axis=0)
    mean = np.divide(np.where(valid, train, 0).sum(axis=0), count, out=np.zeros(train.shape[1]), where=count > 0)
    filled_train = np.where(valid, train, mean)
    sd = filled_train.std(axis=0, ddof=1)
    minv = np.min(np.where(valid, train, np.inf), axis=0)
    maxv = np.max(np.where(valid, train, -np.inf), axis=0)
    keep = (count >= 2) & (maxv > minv) & np.isfinite(sd) & (sd > 0)
    if not keep.any():
        raise ValueError("No varying usable voxels")
    trainz = (filled_train[:, keep]-mean[keep])/sd[keep]
    center = trainz.mean(axis=0)
    trainz -= center
    valid_all = np.isfinite(all_values[:, keep]) & (all_values[:, keep] != 0)
    allz = (np.where(valid_all, all_values[:, keep], mean[keep])-mean[keep])/sd[keep]-center
    return trainz, allz, keep


def pca_reference(trainz, allz, ages, tr, ev):
    with threadpool_limits(limits=4):
        _, s, vt = linalg.svd(trainz, full_matrices=False, lapack_driver="gesdd", check_finite=False)
    variance = s*s
    ratio = variance/variance.sum()
    k = int(np.searchsorted(np.cumsum(ratio), .5)+1)
    scores = allz @ vt[:k].T
    scaler = StandardScaler().fit(scores[tr])
    model = SVR(kernel="rbf", C=10., epsilon=1., gamma="scale").fit(scaler.transform(scores[tr]), ages[tr])
    pred = model.predict(scaler.transform(scores))
    return k, float(np.cumsum(ratio)[k-1]), pred


def support_coverage(z, support):
    xs = z[:, support]
    q, r, _ = linalg.qr(xs, mode="economic", pivoting=True, check_finite=False)
    d = np.abs(np.diag(r))
    rank = int(np.sum(d > (np.finfo(float).eps*max(xs.shape)*(d[0] if len(d) else 0))))
    if rank == 0:
        return 0.
    proj = q[:, :rank].T @ z
    return float(np.sum(proj*proj)/np.sum(z*z))


def lasso_select(z, y):
    yc = y-y.mean()
    alpha_max = np.max(np.abs(z.T @ yc))/len(y)
    # Avoid the nearly unregularized tail: it adds dense, slow supports and
    # does not improve the practical 50%-variance feature-count match.
    alphas = np.geomspace(max(alpha_max, 1e-8), max(alpha_max*1e-3, 1e-8), 36)
    with threadpool_limits(limits=4):
        aa, coefs, _ = lasso_path(z, yc, alphas=alphas, max_iter=5000, tol=1e-3)
    candidates = {}
    for j, alpha in enumerate(aa):
        support = np.flatnonzero(coefs[:, j] != 0)
        if not len(support):
            support = np.array([int(np.argmax(np.abs(z.T @ yc)))])
        key = tuple(support.tolist())
        if key not in candidates:
            coverage = support_coverage(z, support)
            candidates[key] = (abs(coverage-.5), len(support), float(alpha), coverage, support)
    best = min(candidates.values(), key=lambda v: (v[0], v[1], -v[2]))
    return best[4], best[2], best[3]


def make_plot(label, name, ages, pca_pred, lasso_pred, tr, ev, train_median):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    xlo, xhi = float(ages.min()-1), float(ages.max()+1)
    grid = np.linspace(xlo, xhi, 100)
    for row, (model_name, pred) in enumerate((("PCA + SVR", pca_pred), ("LASSO + SVR", lasso_pred))):
        for col, (split_name, idx) in enumerate((("Training", tr), ("Validation", ev))):
            ax = axes[row, col]
            y, yhat = ages[idx], pred[idx]
            m = metrics(y, yhat)
            fit = stats.linregress(y, yhat)
            ax.scatter(y, yhat, s=18, alpha=.62, color="#0072b2", edgecolors="none")
            ax.plot(grid, grid, "k--", lw=1.2, label="Ideal y = x")
            ax.plot(grid, fit.intercept+fit.slope*grid, color="#d62728", lw=1.6,
                    label=f"OLS y={fit.slope:.3f}x{fit.intercept:+.1f}")
            ax.axhline(train_median, color="#777777", ls=":", lw=1.2, label="Training median")
            ax.set_title(f"{model_name} · {split_name}\nMAE={m['mae_years']:.3f} y  |  R²={m['r2']:.3f}")
            ax.set_xlim(xlo, xhi); ax.set_ylim(xlo, xhi)
            ax.grid(alpha=.2)
            if row == 1: ax.set_xlabel("Chronological age (years)")
            if col == 0: ax.set_ylabel("Predicted age (years)")
    axes[0, 0].legend(loc="upper left", fontsize=8, frameon=True)
    fig.suptitle(f"Label {label}: {name}\nTraining-only feature selection and scaling", y=.99)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(FIG/f"label_{label:02d}_lasso_svr.jpg", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_saved(out_dir):
    """Regenerate figures and split-wise metrics from the saved predictions."""
    FIG.mkdir(parents=True, exist_ok=True)
    with (out_dir/"predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        predictions = list(csv.DictReader(f))
    ids = np.array([r["subject_id"] for r in predictions])
    ages = np.array([float(r["age_years"]) for r in predictions])
    splits = np.array([r["split"] for r in predictions])
    tr, ev = np.flatnonzero(splits == "training"), np.flatnonzero(splits == "evaluation")
    median = float(np.median(ages[tr]))
    with (out_dir/"region_metrics.csv").open(encoding="utf-8-sig", newline="") as f:
        old = {int(r["label_id"]): r for r in csv.DictReader(f)}
    enriched = []
    for label in range(1, 51):
        key = f"{label:02d}"
        pca_pred = np.array([float(r[f"pca_{key}"]) for r in predictions])
        lasso_pred = np.array([float(r[f"lasso_{key}"]) for r in predictions])
        base = old[label]
        for key in list(base):
            if key != "name":
                base[key] = float(base[key])
                if key in {"label_id", "atlas_voxels", "usable_voxels", "pca_n_components", "lasso_n_features"}:
                    base[key] = int(base[key])
        name = base["name"]
        for model_name, pred in (("pca", pca_pred), ("lasso", lasso_pred)):
            for split_name, idx in (("train", tr), ("validation", ev)):
                m = metrics(ages[idx], pred[idx])
                base[f"{model_name}_{split_name}_mae_years"] = m["mae_years"]
                base[f"{model_name}_{split_name}_rmse_years"] = m["rmse_years"]
                base[f"{model_name}_{split_name}_r2"] = m["r2"]
        make_plot(label, name, ages, pca_pred, lasso_pred, tr, ev, median)
        enriched.append(base)
    write_csv(out_dir/"region_metrics.csv", enriched)
    ordered = sorted(enriched, key=lambda r: float(r["lasso_validation_mae_years"]))
    fig, axes = plt.subplots(1, 2, figsize=(14, 18), sharey=True)
    y = np.arange(len(ordered)); height = .38
    for ax, split_name, title in ((axes[0], "train", "Training MAE (in-sample)"), (axes[1], "validation", "Validation MAE")):
        pca = np.array([float(r[f"pca_{split_name}_mae_years"]) for r in ordered])
        lasso = np.array([float(r[f"lasso_{split_name}_mae_years"]) for r in ordered])
        ax.barh(y-height/2, pca, height, label="PCA + SVR", color="#4c78a8")
        ax.barh(y+height/2, lasso, height, label="LASSO + SVR", color="#f28e2b")
        ax.set_title(title); ax.set_xlabel("MAE (years)"); ax.grid(axis="x", alpha=.25)
    axes[0].set_yticks(y, [f"{r['label_id']:02d} · {r['name']}" for r in ordered], fontsize=7)
    axes[0].invert_yaxis(); axes[1].legend(loc="lower right")
    fig.suptitle("Per-tract age prediction error: PCA vs LASSO features", y=.995)
    fig.tight_layout(rect=(0, 0, 1, .99))
    fig.savefig(FIG/"mae_comparison_training_validation.jpg", dpi=160, bbox_inches="tight")
    plt.close(fig)
    generate_doc(enriched, out_dir)


def run(data_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir/"overview.json").read_text(encoding="utf-8"))
    regions = {int(r["label"]): r for r in meta["tracts"]}
    ids = np.load(data_dir/"matrix_subject_ids.npy", allow_pickle=False).astype(str)
    labels = np.load(data_dir/"voxel_labels.npy", mmap_mode="r")
    coordinates = np.load(data_dir/"voxel_coordinates.npy", mmap_mode="r")
    matrix = np.load(data_dir/"coupling_matrix.npy", mmap_mode="r")
    subjects = list(csv.DictReader((data_dir/"subject_manifest.csv").open(encoding="utf-8-sig", newline="")))
    sm = {r["id"]: float(r["age"]) for r in subjects}
    ages = np.array([sm[i] for i in ids], dtype=float)
    if matrix.shape != (len(ids), len(labels)) or len(regions) != 50:
        raise ValueError("Unexpected dashboard result dimensions or tract count")
    groups = np.minimum((ages//10).astype(int), 8)
    tr, ev = train_test_split(np.arange(len(ages)), test_size=.2, random_state=42, stratify=groups)
    rows, allpred, summaries = [], {}, []
    predictions = {"subject_id": ids.tolist(), "age_years": ages.tolist(), "split": np.where(np.isin(np.arange(len(ages)), tr), "training", "evaluation").tolist()}
    for label in range(1, 51):
        source = np.flatnonzero(labels == label)
        raw = np.asarray(matrix[:, source], dtype=float)
        ztr, zall, keep = preprocess(raw[tr], raw)
        k, pcov, pcapred = pca_reference(ztr, zall, ages, tr, ev)
        support, alpha, coverage = lasso_select(ztr, ages[tr])
        scaler = StandardScaler().fit(zall[tr][:, support])
        model = SVR(kernel="rbf", C=10., epsilon=1., gamma="scale").fit(scaler.transform(zall[tr][:, support]), ages[tr])
        lpred = model.predict(scaler.transform(zall[:, support]))
        name = regions[label].get("name_zh", regions[label]["name"])
        pm, lm = metrics(ages[ev], pcapred[ev]), metrics(ages[ev], lpred[ev])
        record = {"label_id": label, "name": name, "atlas_voxels": len(source), "usable_voxels": int(keep.sum()),
                  "pca_n_components": k, "pca_cumulative_variance": pcov,
                  "lasso_n_features": len(support), "lasso_variance_coverage": coverage, "lasso_alpha": alpha,
                  "pca_eval_mae_years": pm["mae_years"], "pca_eval_rmse_years": pm["rmse_years"], "pca_eval_r2": pm["r2"],
                  "lasso_eval_mae_years": lm["mae_years"], "lasso_eval_rmse_years": lm["rmse_years"], "lasso_eval_r2": lm["r2"],
                  "lasso_train_mae_years": metrics(ages[tr], lpred[tr])["mae_years"]}
        summaries.append(record); allpred[label] = (pcapred, lpred)
        for i in range(len(ids)):
            predictions[f"pca_{label:02d}"] = predictions.get(f"pca_{label:02d}", [])
            predictions[f"lasso_{label:02d}"] = predictions.get(f"lasso_{label:02d}", [])
            predictions[f"pca_{label:02d}"].append(float(pcapred[i])); predictions[f"lasso_{label:02d}"].append(float(lpred[i]))
        selected_rows=[]
        for j in support:
            column=int(source[np.flatnonzero(keep)[j]])
            ijk=coordinates[column]
            selected_rows.append(dict(local_feature=int(j), original_voxel_column=column, i=int(ijk[0]), j=int(ijk[1]), k=int(ijk[2])))
        write_csv(out_dir/f"label_{label:02d}_selected_voxels.csv", selected_rows)
        make_plot(label, name, ages, pcapred, lpred, tr, ev, float(np.median(ages[tr])))
        print(f"{label:02d}/50 {name}: features={len(support)}, variance={coverage:.3f}, PCA MAE={pm['mae_years']:.3f}, LASSO MAE={lm['mae_years']:.3f}", flush=True)
    write_csv(out_dir/"region_metrics.csv", summaries)
    write_csv(out_dir/"predictions.csv", [dict(subject_id=ids[i], age_years=ages[i], split=predictions["split"][i], **{k:v[i] for k,v in predictions.items() if k.startswith(("pca_", "lasso_"))}) for i in range(len(ids))])
    groups_rows=[]
    for r in summaries:
        label=r["label_id"]
        for g in sorted(set(groups[ev])):
            ix=ev[groups[ev]==g]
            pm,lm=allpred[label]
            group_name=f"{g*10}+" if g==8 else f"{g*10}-{g*10+9}"
            groups_rows.append(dict(label_id=label,name=r["name"],age_group=group_name,n=len(ix),pca_mae_years=metrics(ages[ix],pm[ix])["mae_years"],lasso_mae_years=metrics(ages[ix],lm[ix])["mae_years"]))
    write_csv(out_dir/"evaluation_by_age_group.csv",groups_rows)
    write_csv(out_dir/"split.csv",[dict(subject_id=ids[i],split="training" if i in set(tr) else "evaluation",age_years=ages[i]) for i in range(len(ids))])
    plot_saved(out_dir)


def generate_doc(rows, out_dir):
    ordered=sorted(rows,key=lambda x:float(x.get("lasso_validation_mae_years", x.get("lasso_eval_mae_years", 0))))
    mean_features=np.mean([r["lasso_n_features"] for r in rows])
    lines=["# 各神經束 LASSO 特徵選擇與 PCA-SVR 比較", "", "## 分析目的", "", "逐條 JHU 神經束使用 LASSO 從原始 voxel coupling 中選出稀疏特徵，再以 RBF-SVR 預測年齡。每束各自訓練；報告另以同一資料、同一切分、同樣 SVR 設定建立 PCA-SVR 基準。", "", "## 特徵數與 50% 資訊量基準", "", f"PCA 僅用訓練集估計缺失補值、標準化及主成分，選取累積解釋變異首次達到 50% 的最少主成分數。LASSO 使用訓練集年齡監督建立 alpha path；對每個非零係數 voxel 集合，計算其在標準化訓練 voxel 矩陣張成空間中可保留的總變異比例，選擇最接近 50% 的集合，差距相同時選特徵較少者。這使輸入資訊量以訓練集 voxel 變異作可比較近似，並非保證與 PCA 相同的預測資訊或年齡解釋變異。平均每束選取 **{mean_features:.1f} 個 voxel**。", "", "LASSO alpha 從 alpha-max 到 alpha-max × 0.001 取 36 個對數間距候選值，再依 50% 變異覆蓋目標選擇。alpha 是依這個資訊量目標決定，沒有用 validation 調參，也不是交叉驗證挑出的預測最佳 alpha。", "", "## 資料切分與模型", "", "- 1,064 位受試者；stratified 80/20，固定 random_state=42，年齡層 50–59、60–69、70–79、80+。", "- 前處理僅用 training：0/非有限值視為缺失；欄位平均補值、sample-SD 標準化；少於 2 個有效值或常數欄位排除。", "- 本文將 20% 保留樣本稱為 validation；該 split 與原 PCA-SVR 分組相同，而且曾在先前分析中查看，非獨立驗證集。", "- PCA 與 LASSO 都使用 SVR RBF、C=10、epsilon=1 年、gamma=scale；輸入另以 training-only StandardScaler 標準化。", "- Training MAE 是模型訓練資料上的誤差，會偏樂觀；validation MAE 是較合適的泛化參考。", "", "## PCA 與 LASSO 的 MAE 比較", "", "下圖逐條比較 training 與 validation MAE；左側 training MAE 是 in-sample，右側 validation MAE 來自保留樣本。", "", "![各神經束的 PCA/LASSO training 與 validation MAE 比較](figures/lasso_svr/mae_comparison_training_validation.jpg)", "", "## 各神經束結果", "", "每張圖以四格呈現 PCA/LASSO × training/validation 的實際年齡與預測年齡，含 y=x 參考線、OLS 描述線及 training 年齡中位數 baseline。各格標出 MAE 與 R²。", "", "| Label | 神經束 | PCA train MAE | LASSO train MAE | PCA validation MAE | LASSO validation MAE | PCA PCs | LASSO features | LASSO variance coverage | 圖 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in ordered:
        label=r["label_id"]
        lines.append(f"| {label} | [{r['name']}](figures/lasso_svr/label_{label:02d}_lasso_svr.jpg) | {float(r.get('pca_train_mae_years', r.get('pca_eval_mae_years', 0))):.3f} | {float(r.get('lasso_train_mae_years', 0)):.3f} | {float(r.get('pca_validation_mae_years', r.get('pca_eval_mae_years', 0))):.3f} | {float(r.get('lasso_validation_mae_years', r.get('lasso_eval_mae_years', 0))):.3f} | {r['pca_n_components']} | {r['lasso_n_features']} | {r['lasso_variance_coverage']:.1%} | [圖](figures/lasso_svr/label_{label:02d}_lasso_svr.jpg) |")
    lines += ["", "完整 subject-level prediction、年齡組結果及每束選取 voxel 清單留在本機 `outputs/exploratory_lasso_label_svr/`，不放進網頁。", "", "## 重繪圖表", "", "```powershell", "python src/exploratory_lasso_label_svr.py --plot-only", "```", "", "預設讀取 `outputs/exploratory_lasso_label_svr/predictions.csv` 重算 split-wise 指標、繪製圖表並更新本報告；不重新執行 LASSO/PCA。", ""]
    DOC.write_text("\n".join(lines),encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=DEFAULT_DATA)
    parser.add_argument("--output-dir",type=Path,default=DEFAULT_OUT)
    parser.add_argument("--plot-only",action="store_true",help="Regenerate split-wise figures and report from saved predictions")
    args=parser.parse_args()
    if args.plot_only:
        plot_saved(args.output_dir)
    else:
        run(args.data_dir,args.output_dir)
