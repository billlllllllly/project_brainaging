"""Static PCA score and explained-variance figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from voxel_top_pca import GROUPS, COLORS, age_groups


def render(output_dir, result, ages, fraction, dpi):
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    scores = result["scores"]
    groups = age_groups(ages)
    ratio = result["explained_variance_ratio"]
    pcs = scores.shape[1]

    def caption(pc):
        return f"PC{pc+1}（{100*ratio[pc]:.2f}%）"


    pairs=[(0,1),(0,2),(1,2)] if pcs>=3 else [(0,1)] if pcs>=2 else [(0, None)]
    fig,axes=plt.subplots(1,len(pairs),figsize=(5*len(pairs),4.8),squeeze=False)
    for ax,(a,b) in zip(axes[0],pairs):
        for group,color in zip(GROUPS,COLORS):
            ix=groups==group
            if not ix.any():
                continue
            y = scores[ix, b] if b is not None else np.zeros(ix.sum())
            ax.scatter(scores[ix,a],y,s=14,alpha=.55,color=color,linewidths=0,label=f"{group}（n={ix.sum()}）")
            ax.scatter(np.mean(scores[ix,a]),np.mean(y),s=90,color=color,marker="X",edgecolors="white",linewidths=.7)
        ax.set(xlabel=caption(a),ylabel=caption(b) if b is not None else "");ax.grid(alpha=.18);ax.legend(frameon=False,fontsize=9)
    fig.suptitle(f"前 {fraction*100:g}% voxel 的受試者 PCA｜{len(ages)} 人 × {result['weights'].shape[1]} 特徵",fontsize=13)
    fig.text(.5,.025,"每點一人；X 為年齡組中心。先以年齡差異選特徵，再在同一批人做 PCA：屬探索性呈現，非獨立分類驗證。",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.065,1,.93));fig.savefig(output_dir/"pca_scores.jpg",dpi=dpi);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2))
    first=min(20,len(ratio));axes[0].bar(np.arange(1,first+1),ratio[:first]*100,color="#407fa5")
    axes[0].set(xlabel="主成分",ylabel="解釋變異比例（%）",title=f"前 {first} 個主成分")
    axes[1].plot(np.arange(1,len(ratio)+1),result["cumulative_variance_ratio"]*100,color="#407fa5")
    for target in (80,90,95):axes[1].axhline(target,color="#89939c",linestyle="--",linewidth=.7)
    axes[1].set(xlabel="累積主成分數",ylabel="累積解釋變異（%）",ylim=(0,101),title="完整變異光譜")
    fig.tight_layout();fig.savefig(output_dir/"explained_variance.jpg",dpi=dpi);plt.close(fig)
