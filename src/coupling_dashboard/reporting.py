"""Export exact numerical diagnostics, batch figures, and an aggregate report."""
import csv
import io
import json
import zipfile

import numpy as np

from .group_statistics import GROUPS, age_groups, csv_text
from .normal_qq import normal_qq
from .subject_distributions import summarize_subject_means
from .voxel_ecdf import summarize_voxel_ecdf

COLORS = ['#2457d6', '#27873e', '#e18b20', '#d52f2f']


def export_diagnostics(output, overview, matrix, labels, features, make_plots=True):
    ages = np.array([s['age'] for s in overview['subjects']])
    bins = age_groups(ages)
    diagnostic_dir = output/'diagnostics'
    diagnostic_dir.mkdir()
    plots = output/'plots'
    if make_plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plots.mkdir()
    qq_rows = []
    archive = zipfile.ZipFile(output/'subject_mean_plots.zip', 'w', zipfile.ZIP_DEFLATED) if make_plots else None
    try:
        for j, tract in enumerate(overview['tracts']):
            label = tract['label']
            ecdf = summarize_voxel_ecdf(matrix[:, labels == label], ages)
            means = summarize_subject_means(features['mean'][:, j], ages)
            data = dict(label=label, name=tract['name'], voxel_ecdf=ecdf,
                        subject_mean_distribution=means, metrics={})
            for metric in ('mean', 'median'):
                values = features[metric][:, j]
                qq = dict(all=normal_qq(values), groups=[normal_qq(values[bins == i]) for i in range(4)])
                data['metrics'][metric] = dict(normal_qq=qq)
                for name, item in [('all', qq['all']), *zip(GROUPS, qq['groups'])]:
                    qq_rows.append(dict(label=label, name=tract['name'], metric=metric, group=name,
                                        n=item['n'], ppcc_r=item['r'], reason=item['reason']))
                if make_plots:
                    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
                    s = tract['stats'][metric]
                    for i,g in enumerate(GROUPS):
                        axes[0,0].scatter(ages[bins == i], values[bins == i], s=8, alpha=.4, color=COLORS[i], label=f'{g} (n={(bins == i).sum()})')
                    grid = np.linspace(ages.min(), ages.max(), 100)
                    x = (grid-65)/10
                    prediction = s['intercept65']+s['slope10']*x
                    se = np.sqrt(np.maximum(0,s['cov00']+2*x*s['cov01']+x*x*s['cov11']))
                    axes[0,0].plot(grid,prediction,color='black')
                    axes[0,0].fill_between(grid,prediction-1.959963984540054*se,prediction+1.959963984540054*se,color='black',alpha=.12)
                    axes[0,0].set(xlabel='Age (years)',ylabel=f'Subject regional {metric}',title=f"Slope/10y={s['slope10']:.4g}; q={s['q']}")
                    axes[0,0].legend(fontsize=7)
                    for ax, name, item in [(axes[0,1], 'All subjects', qq['all']),
                                           *[(axes[1,i] if i < 3 else axes[0,2], GROUPS[i], qq['groups'][i]) for i in range(4)]]:
                        if item['points']:
                            points = np.array(item['points'])
                            ax.scatter(points[:,0], points[:,1], s=7, alpha=.5)
                            if item['fit']:
                                xx=points[[0,-1],0]
                                ax.plot(xx,item['fit'][0]*xx+item['fit'][1],color='black',linestyle='--')
                        ax.set(title=f"{name}: PPCC r={item['r']}",xlabel='Theoretical normal quantile',ylabel='Ordered coupling')
                    fig.suptitle(f'JHU {label:02}: {tract["name"]} / {metric}')
                    fig.tight_layout()
                    fig.savefig(plots/f'label_{label:02}_{metric}_regression_qq.png',dpi=140)
                    plt.close(fig)
            (diagnostic_dir/f'label_{label:02}.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf-8')
            if make_plots:
                fig,axes=plt.subplots(1,2,figsize=(12,5.7))
                for i,g in enumerate(means['groups']):
                    if g['n']:
                        b=dict(med=g['median'],q1=g['q1'],q3=g['q3'],whislo=g['whisker_low'],whishi=g['whisker_high'],fliers=[])
                        axes[0].bxp([b],positions=[i+1],showfliers=False,widths=.45)
                        jitter=np.array([((k*37)%101/100-.5)*.35 for k in range(g['n'])])
                        axes[0].scatter(i+1+jitter,g['values'],s=6,color=COLORS[i],alpha=.45)
                        sorted_values=np.sort(g['values'])
                        # Start at zero and extend the right-continuous ECDF through 100%.
                        pad=max(np.ptp(sorted_values),abs(sorted_values[0]),1.)*.02
                        axes[1].step(np.r_[sorted_values[0]-pad,sorted_values,sorted_values[-1]+pad],
                                     np.r_[0,np.arange(1,g['n']+1)/g['n'],1],where='post',color=COLORS[i],label=f"{g['group']} (n={g['n']})")
                axes[0].set(xticks=range(1,5),xticklabels=GROUPS,ylabel='Subject regional mean coupling',xlabel='Age group (years)')
                axes[1].set(xlabel='Subject regional mean coupling',ylabel='Cumulative fraction of subjects',ylim=(0,1))
                axes[1].legend()
                fig.suptitle(f'JHU {label:02}: {tract["name"]}')
                fig.tight_layout()
                for ext in ('png','svg'):
                    path=plots/f'label_{label:02}_subject_means.{ext}'
                    fig.savefig(path,dpi=300)
                    archive.write(path,path.name)
                plt.close(fig)
                csv_stream=io.StringIO(newline='')
                writer=csv.writer(csv_stream)
                writer.writerow(['subject_id','age','age_group','label','mean_coupling'])
                writer.writerows([s['id'],s['age'],GROUPS[bins[i]],label,features['mean'][i,j]] for i,s in enumerate(overview['subjects']))
                archive.writestr(f'label_{label:02}_subject_means.csv','\ufeff'+csv_stream.getvalue())
                fig,axes=plt.subplots(1,2,figsize=(12,5))
                thresholds=np.array(ecdf['thresholds'])
                for i,g in enumerate(ecdf['groups']):
                    if g['mean'] is not None:
                        mean=np.array(g['mean'])
                        axes[0].plot(thresholds,mean,color=COLORS[i],label=f"{g['group']} (n={g['n']})")
                        if g['sd'] is not None:
                            sd=np.array(g['sd'])
                            axes[0].fill_between(thresholds,np.maximum(0,mean-sd),np.minimum(1,mean+sd),alpha=.15,color=COLORS[i])
                            axes[1].plot(thresholds,g['variance'],color=COLORS[i])
                axes[0].set(xlabel='Voxel coupling threshold',ylabel='Mean fraction of voxels <= threshold',ylim=(0,1))
                axes[1].set(xlabel='Voxel coupling threshold',ylabel='Between-subject sample variance (fraction squared)')
                axes[0].legend()
                fig.suptitle(f'JHU {label:02}: subject voxel ECDF / mean +/- 1 SD (not CI)')
                fig.tight_layout()
                fig.savefig(plots/f'label_{label:02}_voxel_ecdf.png',dpi=180)
                plt.close(fig)
            if j % 10 == 0 or j+1 == len(overview['tracts']):
                print(f'Diagnostics/plots {j+1}/{len(overview["tracts"])}',flush=True)
        if archive:
            archive.writestr('manifest.json',json.dumps(dict(n_subjects=len(ages),n_labels=len(overview['tracts']),
                                                           groups=overview['meta']['groups']),ensure_ascii=False))
            archive.writestr('README.txt','Each point is one subject. Box: linear Q1/Q3 and median; whiskers: 1.5 IQR. ECDF denominator: subjects within age group. Original subject values retained.\n')
    finally:
        if archive:
            archive.close()
    (output/'normal_qq_summary.csv').write_text(csv_text(qq_rows),encoding='utf-8',newline='')


def write_analysis_report(output, overview, voxel, group_report, settings):
    m=overview['meta']
    finite=np.isfinite(voxel['p'])
    sig=np.isfinite(voxel['q']) & (voxel['q'] < .05)
    regional=[dict(label=t['label'],name=t['name'],metric=metric,**s)
              for t in overview['tracts'] for metric,s in t['stats'].items()]
    lines=['# 白質 coupling 與年齡：完整重建分析報告','',
           f"分析建立時間（UTC）：{settings['generated_utc']}。本報告以本機原始 MRI 重新計算，未沿用舊 p／q 快取。",'',
           '## 資料與分析單位','',
           f"共 **{m['n_subjects']:,} 位受試者**，年齡 **{m['age_min']:g}–{m['age_max']:g} 歲**；共同遮罩 **{m['n_voxels']:,} 個 voxel**，保留 **{m['n_tracts']} 個 JHU label**。",'',
           '| 年齡組 | 人數 |','|---|---:|',
           *[f'| {g} | {n} |' for g,n in m['groups'].items()],'',
           '每人一筆區域平均值／中位數；逐 voxel 分析則在相同座標比較不同人。未把同一人的 voxel 當成獨立受試者。',
           '共同遮罩是所有人有限且非零位置的交集，包含 JHU 未標記區。沒有重採樣、平滑、補值或刪除受試者。',
           f"年齡 CSV 有 {len(settings['unused_age_csv_ids'])} 個 ID 沒有對應影像；保留於設定檔稽核。",'',
           '## 連續年齡回歸','',
           '`coupling = intercept65 + slope10 × ((age − 65) / 10) + error`','',
           'OLS 估計係數，HC3 異質變異穩健共變異矩陣；雙尾 p、斜率 95% CI 與平均趨勢信賴帶採標準常態近似。',
           'Pearson r 僅描述線性相關；圖中 p／q 檢定年齡斜率。信賴帶不是個人預測區間。',
           f"逐 voxel BH-FDR 集合為 {m['fdr_voxel_family_size']:,} 次；區域平均值／中位數合併為 {m['fdr_tract_family_size']} 次，兩者分開校正。",'',
           f"- 有限 p：{finite.sum():,}；常數位置：{voxel['constant'].sum():,}；無法推論：{(~finite).sum():,}。",
           f"- voxel q < 0.05：**{sig.sum():,}**；正斜率 {np.sum(sig & (voxel['slope10'] > 0)):,}，負斜率 {np.sum(sig & (voxel['slope10'] < 0)):,}。",
           f"- 區域 × 摘要方法 q < 0.05：**{sum(s['q'] is not None and s['q'] < .05 for s in regional)} / {len(regional)}**；這不是神經束條數。",'',
           '## 四組年齡檢定','',
           '傳統單因子 ANOVA 與 Welch ANOVA 比較四組平均值；median-centered Levene 檢查等變異；六種組對分別使用 Welch 雙尾 t-test 與雙樣本 KS。',
           '每種 ANOVA 各一套 BH 家族；t-test 與 KS 各一套家族，涵蓋全部 label、平均／中位數與六組組對。未以 ANOVA 是否顯著篩選組對。',
           '原始 p < 0.05 與校正 q < 0.05 分開報告；平均差的 95% CI 與 Levene p 未校正。Welch ANOVA 的分子、分母自由度另存於 CSV。','',
           '| 檢定 | 次數 | p < .05 | q < .05 | 無法檢定 |','|---|---:|---:|---:|---:|']
    om=[a['omnibus'] for t in group_report['tracts'] for a in t['metrics'].values()]
    pairs=[r for t in group_report['tracts'] for a in t['metrics'].values() for r in a['pairs']]
    for title,prefix,rows in [('ANOVA','anova',om),('Welch ANOVA','welch',om),('Welch t-test','t',pairs),('KS','ks',pairs)]:
        lines.append(f"| {title} | {len(rows)} | {sum(r[prefix+'_significant_p'] for r in rows)} | {sum(r[prefix+'_significant_q'] for r in rows)} | {sum(r[prefix+'_p'] is None for r in rows)} |")
    lines += ['',f"KS 組對中有重複值：{sum(r['ks_ties'] is True for r in pairs)} / {len(pairs)}。KS 標準 p 以連續分布為前提，存在重複值時需審慎解讀。",
              'ANOVA／t-test 比較的是個人摘要值的母體平均；KS 比較個人摘要值的分布，不是 voxel 平均 ECDF。p ≥ .05 不能證明相同。','',
              '## ECDF、盒狀圖與常態圖','',
              '- 每人的 voxel ECDF = 該人 coupling ≤ 門檻的 voxel 數 ÷ 該人該區域 voxel 數。各組曲線對受試者等權平均。',
              '- 跨人 variance 使用 n−1，SD = sqrt(variance)；圖帶為平均 ±1 SD 並裁切於 [0,1]，不是 SEM 或 CI。JSON 保留未裁切 SD。',
              '- voxel 門檻由完整範圍等距與 pooled quantile 聯集取樣；每個門檻的比例由完整資料計數，沒有截尾或刪除極值。',
              '- 每人 voxel ECDF AUC 先精確積分，再在年齡組內等權平均；四組個人 AUC 盒狀圖、CSV 與方法見本機 `subject_auc/subject_auc_report.md`。',
              '- 個人平均 coupling 盒狀圖使用線性插值分位數、1.5 IQR 鬚線，所有點均保留。累積人數比例的分母為各組人數。',
              '- 常態 probability plot 使用 Filliben 理論分位數，PPCC r 是圖點的線性程度；不是年齡相關係數或正式常態性檢定。常數／不足三人保留原因。','',
              '## 區域年齡關聯完整表','',
              '| JHU | 區域 | 摘要 | 每10歲斜率 | 95% CI | Pearson r | p | q |','|---:|---|---|---:|---|---:|---:|---:|']
    def fmt(v):
        return 'NA' if v is None else f'{v:.6g}'
    for s in regional:
        lines.append(f"| {s['label']} | {s['name']} | {s['metric']} | {fmt(s['slope10'])} | [{fmt(s['ci_low'])}, {fmt(s['ci_high'])}] | {fmt(s['r'])} | {fmt(s['p'])} | {fmt(s['q'])} |")
    lines += ['', '## 可重現性與驗證','',
              '- 每份 MRI 均檢查 shape、affine 與有編碼的 qform／sform；檢查 subject ID 唯一、年齡配對及跨檔案 ID 順序。',
              '- float64 保存 coupling；區域摘要、圖表及回歸共用同一份矩陣。',
              '- 來源 MRI／CSV／圖譜／XML 與程式版本雜湊保存在 manifest／settings。兩次影像讀取之間驗證來源未變。',
              '- 輸出包含 SHA256 manifest；服務啟動時核對檔案，從 voxel 矩陣重算全部區域摘要、回歸／HC3 與 BH。驗證失敗時不提供結果。',
              '- 自動測試使用獨立矩陣 HC3、Welch 公式與 BH 參考值，另檢查錯置／竄改快取與合成 NIfTI 到 API 的流程。','',
              '## 研究限制','',
              '未控制性別、頭動、站點、疾病或其他共變項。共同有效範圍不代表組織純度或配準正確，也無法分辨真零和缺失填零。線性模型未檢查非線性年齡型態；HC3 不會消除極端值或解決個體不獨立問題。',
              '這是全體資料的橫斷面探索分析，不能推論因果、同一人隨年齡的改變或獨立測試集 brain-age prediction 表現。FDR 控制依所宣告家族及其適用的相依條件解讀。','',
              '## 輸出與重跑','',
              '- `tract_age_associations.csv`／`voxel_age_associations.csv`：完整年齡回歸與狀態。',
              '- `age_group_*.csv`／`age_group_report.md`：各組描述統計與所有分齡檢定。',
              '- `normal_qq_summary.csv`、`diagnostics/label_XX.json`：每區域／摘要／年齡組 Q–Q 與 ECDF、SD、variance。',
              '- `plots/`：回歸與 Q–Q、個人平均值盒狀圖／ECDF、voxel ECDF 與 variance；`subject_mean_plots.zip`：全部區域的個人平均圖與 CSV。',
              '- `*.nii`：斜率、Pearson r、p、q、顯著遮罩、平均 coupling、有效人數、共同遮罩與圖譜；除二元遮罩外，範圍外均為 NaN。',
              '- `analysis_settings.json`、`subject_manifest.csv`、`validation_manifest.json`：來源、方法、版本、雜湊與一致性檢查。','',
              '```powershell','python src/build_coupling_dashboard.py --output-dir outputs/coupling_dashboard_new',
              'python src/serve_coupling_dashboard.py --results outputs/coupling_dashboard_new --open','```','',
              '重建時請使用不存在或空的輸出資料夾，避免混用舊結果。個別受試者資料留在本機 `outputs/`，不加入 Git。','',
              '方法文件：[SciPy t-test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html)、[ANOVA](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f_oneway.html)、[KS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html)、[probplot](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.probplot.html)。','']
    (output/'analysis_report.md').write_text('\n'.join(lines),encoding='utf-8')
