"""Generate subject-level voxel ECDF AUC, group statistics and Markdown figures."""
import argparse
import csv
import json
from pathlib import Path
import textwrap

import numpy as np

from .group_statistics import GROUPS, age_groups
from .voxel_ecdf import summarize_subject_auc

COLORS = ('#2457d6', '#27873e', '#e18b20', '#d52f2f')


def export_auc_report(output, overview, matrix, labels, make_plots=True):
    """Write local-only subject CSV, group CSV, report and one plot/group/label."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Refusing to mix AUC reports in {output}')
    output.mkdir(parents=True, exist_ok=True)
    subjects = overview['subjects']
    ages = np.array([s['age'] for s in subjects])
    bins = age_groups(ages)
    labels = np.asarray(labels)
    tracts = sorted(overview['tracts'], key=lambda t: t['label'])
    if (matrix.shape != (len(subjects), len(labels)) or not tracts or
            len({t['label'] for t in tracts}) != len(tracts)):
        raise ValueError('Subject, voxel or label dimensions disagree')
    if make_plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        (output/'figures').mkdir()
    missing = sorted(set(range(1, 51)) - {t['label'] for t in tracts})
    lines = [
        '# 每位受試者的 voxel ECDF AUC：四年齡組 × JHU labels',
        '', f'受試者：{len(subjects)} 人；有效 labels：{len(tracts)}；'
        f'圖數：{len(tracts)*4 if make_plots else 0}。',
        f'共同遮罩內缺少的 JHU 1–50 labels：{missing or "無"}。缺少者不虛構結果。',
        '', '## 計算流程', '',
        '1. 使用共同遮罩，依 JHU label 擷取每位受試者的全部 voxel。',
        '2. 對每人獨立建立階梯 ECDF：F_i(x) = count(v_ij ≤ x) / m_i。',
        '3. 同一 label 的四組共用 [L, U]：沿用 voxel ECDF 圖的全體極值與 1% 邊界。',
        '4. 精確積分 A_i = ∫[L,U] F_i(x) dx = mean_j(U − clip(v_ij,L,U))。',
        '   完整範圍包住所有 voxel，因此 A_i = U − mean_j(v_ij)。不使用取樣曲線的梯形近似。',
        '5. 正規化 a_i = A_i / (U − L)，介於 0–1；另保留原始 AUC。',
        '6. 各人等權，在 [50,60)、[60,70)、[70,80)、[80,∞) 四組計算 mean(a_i)。',
        '7. 盒狀圖使用組內每人的 a_i（不是只有組平均一點）；菱形為組平均，'
        '橫線為中位數，盒為 Q1–Q3，鬚為 1.5 IQR，保留所有個人資料點。',
        '   同一 label 的四張圖使用相同 y 軸範圍，方便比較；不同 label 的範圍可不同。',
        '', '**限制：** 全範圍 ECDF AUC 是區域平均 coupling 的反向線性轉換，'
        '無法額外反映分布形狀；AUC 越大代表平均 coupling 越低。'
        '不同 label 採各自積分範圍，不宜直接用 AUC 比較不同神經束的絕對 coupling。'
        '若用作腦齡模型特徵，積分邊界必須僅由訓練資料決定。',
        '', '個人層級 CSV 留在本機，不上傳 Git；群組摘要：'
        '[age_group_auc.csv](age_group_auc.csv)。', '',
        '## 各 label 結果', '',
    ]
    summary_fields = ['label','name','age_group','n','lower','upper','mean_raw_auc',
                      'mean_normalized_auc','sd_normalized_auc','q1','median','q3',
                      'whisker_low','whisker_high']
    with (output/'subject_auc.csv').open('w',encoding='utf-8-sig',newline='') as sf, \
         (output/'age_group_auc.csv').open('w',encoding='utf-8-sig',newline='') as gf:
        sw = csv.writer(sf)
        sw.writerow(['subject_id','age','age_group','label','lower','upper','raw_auc','normalized_auc'])
        gw = csv.DictWriter(gf,fieldnames=summary_fields)
        gw.writeheader()
        for tract in tracts:
            label, name = tract['label'], tract['name']
            result = summarize_subject_auc(matrix[:, labels == label], ages)
            lo, hi = result['bounds']
            a = np.array(result['normalized_auc'])
            sw.writerows([s['id'], s['age'], GROUPS[bins[i]], label, lo, hi,
                          result['raw_auc'][i], a[i]] for i,s in enumerate(subjects))
            pad = max(float(np.ptp(a))*.08, .005)
            ylim = (max(0., float(a.min())-pad), min(1., float(a.max())+pad))
            lines += [f'### JHU {label:02} · {name}', '',
                      f'共同積分範圍：[{lo:.8g}, {hi:.8g}]；voxel 數／人：{int((labels == label).sum())}。',
                      '', '| 年齡組 | n | 平均原始 AUC | 平均正規化 AUC | SD | Q1 | Median | Q3 |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|']
            fmt = lambda x: 'NA' if x is None else f'{x:.6g}'
            for g in result['groups']:
                gw.writerow(dict(label=label,name=name,age_group=g['group'],n=g['n'],
                                 lower=lo,upper=hi,mean_raw_auc=g['mean_raw_auc'],
                                 mean_normalized_auc=g['mean'],sd_normalized_auc=g['sd'],
                                 **{key:g[key] for key in ('q1','median','q3','whisker_low','whisker_high')}))
                lines.append(f"| {g['group']} | {g['n']} | " + ' | '.join(fmt(g[k]) for k in
                             ('mean_raw_auc','mean','sd','q1','median','q3')) + ' |')
            lines.append('')
            if make_plots:
                for i,g in enumerate(result['groups']):
                    fig, ax = plt.subplots(figsize=(4.8,4.5))
                    if g['n']:
                        b = dict(med=g['median'],q1=g['q1'],q3=g['q3'],
                                 whislo=g['whisker_low'],whishi=g['whisker_high'],fliers=[])
                        ax.bxp([b],positions=[1],widths=.34,showfliers=False,
                               patch_artist=True,boxprops=dict(facecolor=COLORS[i],alpha=.23))
                        jitter = ((np.arange(g['n'])*37)%101/100-.5)*.28
                        ax.scatter(1+jitter,g['values'],s=8,color=COLORS[i],alpha=.4)
                        ax.scatter(1,g['mean'],marker='D',s=58,color='black',zorder=5,
                                   label=f"Mean = {g['mean']:.5f}")
                        ax.legend(loc='best',fontsize=9)
                    else:
                        ax.text(.5,.5,'No subjects',transform=ax.transAxes,ha='center')
                    ax.set(xlim=(.5,1.5),ylim=ylim,xticks=[1],
                           ylabel='Normalized subject ECDF AUC (0–1)')
                    ax.set_xticklabels([f"{g['group']} years (n={g['n']})"])
                    ax.grid(axis='y',alpha=.2)
                    ax.set_title(f'JHU {label:02} | '+textwrap.fill(name,43),fontsize=10)
                    fig.tight_layout()
                    path = f'figures/label_{label:02}_group_{i+1}.png'
                    fig.savefig(output/path,dpi=150)
                    plt.close(fig)
                    lines += [f"**{g['group']} 歲（n={g['n']}）**", '',
                              f"![JHU {label:02}, {g['group']} subject AUC boxplot]({path})", '']
            print(f'AUC report: JHU {label:02}',flush=True)
    (output/'subject_auc_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('outputs/coupling_dashboard'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/subject_auc'))
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    from .validation import validate_results
    validate_results(args.results)
    overview = json.loads((args.results/'overview.json').read_text(encoding='utf-8'))
    labels = np.load(args.results/'voxel_labels.npy',allow_pickle=False)
    matrix = np.load(args.results/'coupling_matrix.npy',mmap_mode='r',allow_pickle=False)
    try:
        export_auc_report(args.output_dir, overview, matrix, labels, not args.no_plots)
    finally:
        matrix._mmap.close()


if __name__ == '__main__':
    main()
