"""Static voxel-wise normality figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from voxel_depth_age_significance import AGE_LABELS


def render(output_dir, arrays, results, names):
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    labels = arrays["label_ids"]
    label_list = sorted(np.unique(labels))
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    ranges = {}
    for key, minimum in (("rmse_over_null95", 2), ("shapiro_q_score", 1)):
        pooled = np.concatenate([r[key][np.isfinite(r[key])] for r in results])
        ranges[key] = max(minimum, float(np.quantile(pooled, .99))) if pooled.size else minimum
    for label in label_list:
        ix = np.flatnonzero(labels == label)
        fig, axes = plt.subplots(1, 3, figsize=(12, 7), sharey=True)
        for ax, key, title, cmap, vmax in zip(axes,
                ("rmse_over_null95", "shapiro_w", "shapiro_q_score"),
                ("Q–Q RMSE / 常態參考95%上界", "Shapiro W（越接近1越線性）", "−log10(常態性 q)"),
                ("YlOrRd", "viridis", "magma"),
                (ranges["rmse_over_null95"], 1, ranges["shapiro_q_score"])):
            matrix = np.stack([r[key][ix] for r in results], axis=1)
            colormap = plt.get_cmap(cmap).copy()
            colormap.set_bad("#dce2e7")
            image = ax.imshow(matrix, aspect="auto", origin="lower", interpolation="nearest", cmap=colormap, vmin=0, vmax=vmax,
                              extent=(-.5,3.5,.5,len(ix)+.5))
            ax.set_xticks(range(4), AGE_LABELS)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("年齡組")
            fig.colorbar(image, ax=ax, shrink=.7, extend="max" if key != "shapiro_w" else "neither")
        axes[0].set_ylabel("區域內 voxel 編號（原始座標順序）")
        fig.suptitle(f"JHU {label} {names[str(label)]}｜逐 voxel 常態性診斷", fontsize=14)
        fig.text(.5,.025,"RMSE比值>1：超過相同樣本數常態模擬的95%上界（未校正參考）。常態性 q<0.05：BH校正後拒絕常態。灰色為無法計算。", ha="center", fontsize=8)
        fig.tight_layout(rect=(0,.05,1,.94))
        fig.savefig(figures/f"label_{label}_normality.jpg", dpi=150)
        plt.close(fig)
    overview = np.full((len(label_list), len(AGE_LABELS)), np.nan)
    for row, label in enumerate(label_list):
        for group, result in enumerate(results):
            q = result["shapiro_q"][(labels == label) & (result["status"] == "ok")]
            if q.size:
                overview[row, group] = 100 * np.mean(q < .05)
    fig, ax = plt.subplots(figsize=(8, 13))
    image = ax.imshow(overview, aspect="auto", vmin=0, vmax=100, cmap="YlOrRd")
    ax.set_xticks(range(4), AGE_LABELS)
    ax.set_yticks(range(len(label_list)), [f"{label} {names[str(label)]}" for label in label_list], fontsize=8)
    ax.set_title("各白質區域：常態性 q<0.05 的 voxel 比例（%）")
    fig.colorbar(image, ax=ax, label="拒絕常態的 voxel 比例（%）", shrink=.7)
    fig.tight_layout()
    fig.savefig(output_dir/"normality_overview.jpg", dpi=150)
    plt.close(fig)
