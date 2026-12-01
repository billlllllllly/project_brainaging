"""Static plots of voxel-wise associations with age."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def method_summary(arrays, indices, prefix, coefficient):
    q, value = arrays[prefix+"_q"][indices], arrays[coefficient][indices]
    tested = np.isfinite(q)
    positive, negative = (q < .05) & (value > 0), (q < .05) & (value < 0)
    n, pos, neg = int(tested.sum()), int(positive.sum()), int(negative.sum())
    return dict(tested_voxels=n, untestable_voxels=len(indices)-n,
                significant_positive=pos, significant_negative=neg, nonsignificant=n-pos-neg,
                significant_fraction=(pos+neg)/n if n else None,
                positive_fraction=pos/n if n else None, negative_fraction=neg/n if n else None)


def make_metrics(arrays):
    finite = arrays["slope_decade"][np.isfinite(arrays["slope_decade"])]
    maximum = np.max(np.abs(finite)) if len(finite) else 1.
    maximum = max(.01, np.ceil(maximum * 100) / 100)
    return {
        field: dict(caption=caption, min=-limit, max=limit, q_field=q_field)
        for field, caption, limit, q_field in (
            ("slope_decade", "每十歲回歸斜率 β₁₀", maximum, "regression_q"),
            ("pearson_r", "Pearson r", 1., "regression_q"),
            ("spearman_rho", "Spearman ρ", 1., "spearman_q"),
        )
    }


def coefficient_plot(path, arrays, indices, name, label, metrics, dpi):
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.7))
    for ax,(field,metric) in zip(axes,metrics.items()):
        value,q=arrays[field][indices],arrays[metric["q_field"]][indices]
        finite=np.isfinite(value)
        bins=np.linspace(metric["min"],metric["max"],51)
        ax.hist(value[finite],bins=bins,color="#71808f",histtype="step",linewidth=1.4,label="全部可估計 voxel")
        ax.hist(value[(q<.05)&(value<0)],bins=bins,color="#2878b5",alpha=.8,label="顯著負向")
        ax.hist(value[(q<.05)&(value>0)],bins=bins,color="#c44545",alpha=.8,label="顯著正向")
        ax.axvline(0,color="#536779",linestyle="--",linewidth=.8)
        ax.set(xlim=(metric["min"],metric["max"]),xlabel=metric["caption"],ylabel="Voxel 數",title=metric["caption"])
        ax.grid(axis="y",alpha=.2);ax.legend(frameon=False,fontsize=8)
    fig.suptitle(f"Label {label}：{name}｜逐 voxel 年齡關聯",fontsize=13)
    fig.text(.5,.045,"斜率與 Pearson 圖的顯著性依 HC3 回歸 q；Spearman 圖依其獨立校正 q；各方法 q < 0.05",ha="center",fontsize=9)
    fig.text(.5,.012,"使用逐人實際年齡；斜率為每十歲差異；排除數值 0／非有限值；未調整共變項",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.08,1,.92));fig.savefig(path,dpi=dpi);plt.close(fig)


def overview_plot(path, summaries, dpi):
    fig,axes=plt.subplots(1,2,figsize=(15,max(5,len(summaries)*.28+2)),sharey=True)
    y=np.arange(len(summaries))
    labels=[f"{r['label_id']} {r['region_name_zh']}" for r in summaries]
    for ax,prefix,title in zip(axes,("regression","spearman"),("主分析：OLS 年齡斜率（HC3）","補充：Spearman 等級相關")):
        pos=np.array([r[prefix+"_positive_fraction"] or 0 for r in summaries])*100
        neg=np.array([r[prefix+"_negative_fraction"] or 0 for r in summaries])*100
        non=np.array([100-p-n if r[prefix+"_tested_voxels"] else 0 for r,p,n in zip(summaries,pos,neg)])
        ax.barh(y,neg,color="#2878b5",label="顯著負向")
        ax.barh(y,pos,left=neg,color="#c44545",label="顯著正向")
        ax.barh(y,non,left=neg+pos,color="#dce3e9",label="未達顯著")
        ax.set(xlim=(0,100),xlabel="各標籤可檢定 voxel 的百分比（%）",title=title)
        ax.set_yticks(y,labels,fontsize=8);ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis();axes[1].legend(loc="lower right",fontsize=9)
    fig.suptitle("各白質區域：與年齡顯著正向／負向關聯的 voxel 比例",fontsize=15)
    fig.text(.5,.012,"各方法分別對全白質 voxel 作 BH-FDR，q<0.05；比例分母為各方法可檢定數；兩方法不合併成同一顯著名單",ha="center",fontsize=10)
    fig.tight_layout(rect=(0,.035,1,.96));fig.savefig(path,dpi=dpi);plt.close(fig)


def render(output_dir,arrays,metadata,dpi=150):
    plt.rcParams["font.family"]=["Microsoft JhengHei","DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"]=False
    plots = output_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    metrics = make_metrics(arrays)
    summaries = []
    for label in metadata["labels"]:
        indices = np.flatnonzero(arrays["label_ids"] == label)
        name = metadata["names_zh"][str(label)]
        summary = dict(label_id=label, region_name_zh=name)
        for prefix, coefficient in (("regression", "slope_decade"), ("spearman", "spearman_rho")):
            values = method_summary(arrays, indices, prefix, coefficient)
            summary.update({f"{prefix}_{key}": value for key, value in values.items()})
        summaries.append(summary)
        coefficient_plot(plots / f"label_{label:02}_associations.jpg", arrays, indices, name, label, metrics, dpi)
    overview_plot(output_dir/"overview.jpg",summaries,dpi)
    return summaries
