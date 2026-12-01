"""Subject-level age-group tests within each JHU label.

Rebuild exported tables: python -X utf8 group_statistics.py --results results
No voxel pooling, histogram-bin tests, imputation, or silent subject exclusion.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import warnings
from itertools import combinations

import numpy as np
import scipy
from scipy import stats

ROOT = Path(__file__).resolve().parent
ALPHA = 0.05
GROUPS = ('50–60', '60–70', '70–80', '80+')
METRICS = ('mean', 'median')
EXPORTS = ('age_group_descriptive.csv', 'age_group_anova.csv',
           'age_group_ttest.csv', 'age_group_ks.csv',
           'age_group_tests.json', 'age_group_test_settings.json', 'age_group_report.md')


def age_groups(ages):
    ages = np.asarray(ages, dtype=float)
    if ages.ndim != 1 or not np.isfinite(ages).all() or np.any(ages < 50):
        raise ValueError('Age must be a finite 1-D array, all ages >= 50')
    return np.searchsorted([60, 70, 80], ages, side='right')


def finite(value):
    return float(value) if np.isfinite(value) else None


def test_result(function, *samples, **kwargs):
    # Keep numerical warnings with the result; never serialize NaN/Infinity.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = function(*samples, **kwargs)
    return result, '; '.join(str(item.message) for item in caught)


def analyze_groups(values, groups):
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    if (values.ndim != 1 or values.shape != groups.shape or
            not np.isfinite(values).all() or not np.isin(groups, range(4)).all()):
        raise ValueError('One finite value and valid age group are required per subject')
    samples = [values[groups == i] for i in range(4)]
    summaries = []
    for name, sample in zip(GROUPS, samples):
        n = len(sample)
        q1, median, q3 = np.percentile(sample, [25, 50, 75]) if n else (None, None, None)
        summaries.append(dict(group=name, n=n, mean=float(sample.mean()) if n else None,
                              sd=float(sample.std(ddof=1)) if n > 1 else None,
                              median=median, q1=q1, q3=q3,
                              min=float(sample.min()) if n else None,
                              max=float(sample.max()) if n else None))
    omnibus = dict(n=len(values), df_between=3, df_within=len(values)-4,
                   anova_F=None, anova_p=None, eta_squared=None, anova_status='insufficient_group_n',
                   welch_F=None, welch_p=None, welch_df_between=None, welch_df_within=None,
                   welch_status='insufficient_group_n',
                   levene_F=None, levene_p=None, levene_status='insufficient_group_n')
    if all(len(s) >= 2 for s in samples):
        within = sum(float(np.sum((s-s.mean())**2)) for s in samples)
        between = sum(len(s) * float(s.mean()-values.mean())**2 for s in samples)
        omnibus['eta_squared'] = between/(within+between) if within+between > 0 else None
        if all(np.ptp(s) == 0 for s in samples):
            omnibus['anova_status'] = 'zero_within_group_variance'
        else:
            result, warning = test_result(stats.f_oneway, *samples)
            omnibus.update(anova_F=finite(result.statistic), anova_p=finite(result.pvalue),
                            anova_status=warning or 'ok')
        if all(np.ptp(s) > 0 for s in samples):
            result, warning = test_result(stats.f_oneway, *samples, equal_var=False)
            sizes = np.array([len(s) for s in samples], dtype=float)
            weights = sizes / np.array([s.var(ddof=1) for s in samples])
            correction = np.sum((1-weights/weights.sum())**2/(sizes-1))
            omnibus.update(welch_F=finite(result.statistic), welch_p=finite(result.pvalue),
                            welch_df_between=3.0, welch_df_within=15.0/(3.0*correction),
                            welch_status=warning or 'ok')
        else:
            omnibus['welch_status'] = 'zero_group_variance'
        deviations = [np.abs(s-np.median(s)) for s in samples]
        if sum(float(np.sum((d-d.mean())**2)) for d in deviations) > 0:
            result, warning = test_result(stats.levene, *samples, center='median')
            omnibus.update(levene_F=finite(result.statistic), levene_p=finite(result.pvalue),
                            levene_status=warning or 'ok')
        else:
            omnibus['levene_status'] = 'zero_deviation_variance'
    pairs = []
    for a, b in combinations(range(4), 2):
        x, y = samples[a], samples[b]
        row = dict(group_a=GROUPS[a], group_b=GROUPS[b], n_a=len(x), n_b=len(y),
                   mean_difference=float(x.mean()-y.mean()) if len(x) and len(y) else None,
                   t=None, t_df=None, t_p=None, ci_low=None, ci_high=None,
                   t_status='insufficient_group_n', ks_D=None, ks_p=None,
                   ks_status='insufficient_group_n', ks_ties=None)
        if min(len(x), len(y)) >= 2:
            if np.ptp(x) == 0 and np.ptp(y) == 0:
                row['t_status'] = 'zero_standard_error'
            else:
                result, warning = test_result(stats.ttest_ind, x, y, equal_var=False,
                                              alternative='two-sided', nan_policy='raise')
                ci = result.confidence_interval(confidence_level=.95)
                row.update(t=finite(result.statistic), t_df=finite(result.df), t_p=finite(result.pvalue),
                           ci_low=finite(ci.low), ci_high=finite(ci.high), t_status=warning or 'ok')
        if len(x) and len(y):
            result, warning = test_result(stats.ks_2samp, x, y, alternative='two-sided', method='auto')
            row.update(ks_D=finite(result.statistic), ks_p=finite(result.pvalue),
                       ks_ties=len(np.unique(np.r_[x, y])) < len(x)+len(y), ks_status=warning or 'ok')
        pairs.append(row)
    return dict(groups=summaries, omnibus=omnibus, pairs=pairs)


def adjust_family(rows, prefix):
    """BH over the predeclared full family; invalid tests reserve p=1 slots."""
    p = [row[prefix+'_p'] if row[prefix+'_p'] is not None else 1.0 for row in rows]
    q = stats.false_discovery_control(p, method='bh')
    for row, adjusted in zip(rows, q):
        valid = row[prefix+'_p'] is not None
        row[prefix+'_q'] = float(adjusted) if valid else None
        row[prefix+'_significant_p'] = bool(row[prefix+'_p'] < ALPHA) if valid else False
        row[prefix+'_significant_q'] = bool(adjusted < ALPHA) if valid else False


def build_report(overview, arrays):
    subjects, tracts = overview['subjects'], overview['tracts']
    ids = [s['id'] for s in subjects]
    if not ids or any(not isinstance(s, str) or not s.strip() for s in ids) or len(set(ids)) != len(ids):
        raise ValueError('Subject IDs must be nonempty and unique')
    if 'subject_ids' not in arrays or not np.array_equal(arrays['subject_ids'], ids):
        raise ValueError('Tract matrix subject IDs/order must match overview exactly; rebuild results')
    groups = age_groups([s['age'] for s in subjects])
    labels = np.asarray(arrays['labels'])
    tract_ids = [t['label'] for t in tracts]
    if (labels.ndim != 1 or not len(labels) or not np.isfinite(labels).all() or
            np.any(labels <= 0) or not np.array_equal(labels, np.rint(labels)) or
            len(set(labels)) != len(labels) or len(set(tract_ids)) != len(tract_ids) or
            set(labels) != set(tract_ids)):
        raise ValueError('Tract labels must be unique positive integers matching overview')
    for metric in METRICS:
        if arrays[metric].shape != (len(subjects), len(labels)) or not np.isfinite(arrays[metric]).all():
            raise ValueError(f'Invalid subject x label matrix: {metric}')
    positions = {int(label):i for i, label in enumerate(labels)}
    result_tracts, omnibus_rows, pair_rows = [], [], []
    for tract in tracts:
        item = dict(label=int(tract['label']), name=tract['name'], metrics={})
        for metric in METRICS:
            analysis = analyze_groups(arrays[metric][:, positions[tract['label']]], groups)
            item['metrics'][metric] = analysis
            omnibus_rows.append(analysis['omnibus'])
            pair_rows.extend(analysis['pairs'])
        result_tracts.append(item)
    for prefix, rows in [('anova', omnibus_rows), ('welch', omnibus_rows), ('t', pair_rows), ('ks', pair_rows)]:
        adjust_family(rows, prefix)
    counts = {name:int(np.sum(groups == i)) for i, name in enumerate(GROUPS)}
    meta = dict(alpha=ALPHA, significance_rule='p < 0.05 (strict); q < 0.05 reported separately',
                unit='one subject-level regional summary per person per JHU label',
                group_bounds='[50,60), [60,70), [70,80), [80,infinity)', groups=counts,
                n_subjects=len(subjects), n_labels=len(labels), metrics=list(METRICS),
                ttest='Independent two-sided Welch t-test; difference = group_a - group_b; unadjusted 95% CI',
                ks='Two-sided two-sample KS; scipy method=auto; continuous-distribution null',
                anova='Classical one-way ANOVA; Welch ANOVA also reported for unequal variances',
                levene='Median-centered Levene diagnostic; not used to select the primary test; unadjusted p',
                fdr='Separate BH families for classical ANOVA, Welch ANOVA, t-test, KS; all labels and both metrics',
                fdr_omnibus_family_size=len(omnibus_rows), fdr_pairwise_family_size=len(pair_rows),
                invalid_policy='No subject dropping. Untestable p/q=null, significance=false; BH reserves p=1 slots.',
                numpy_version=np.__version__, scipy_version=scipy.__version__,
                notes=[
                    'label 指 JHU 神經束編號；年齡 CSV 的 label 欄則代表年齡。',
                    '平均值／中位數是每人區域內的摘要；檢定比較摘要值的跨人分布，並非區域內全部 voxel 的分布。',
                    '四組互不重疊，60、70、80 歲各進入下一組；50 歲以下會報錯。',
                    'ANOVA 檢查四組平均值，不檢查完整分布；顯著表示至少一組平均值不同。',
                    '傳統 ANOVA 假設獨立樣本、組內常態與等變異；另列 Welch ANOVA 與 Levene 供判讀。',
                    'KS 比較同一 label、同一摘要方法的兩個年齡組；D 是累積分布的最大差距。',
                    'KS 的標準 p 值以連續分布為前提；ks_ties=true 時有重複值，p 的校準可能受影響。',
                    'p<0.05 依要求標記顯著，q 另外控制多重比較；p>=0.05 不等於兩組相同。',
                    '六種兩兩比較全部預先計算，不以 ANOVA 顯著與否篩選；95% CI 未做多重比較校正。',
                    '延用原本共同遮罩和每人特徵；未調整性別、頭動、站點或疾病，非因果推論。'])
    return dict(meta=meta, tracts=result_tracts)


def csv_text(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return '\ufeff'+stream.getvalue()


def export_texts(report):
    descriptive, omnibus, ttests, ks = [], [], [], []
    for tract in report['tracts']:
        for metric, analysis in tract['metrics'].items():
            base = dict(label=tract['label'], name=tract['name'], metric=metric)
            descriptive.extend(dict(**base, **row) for row in analysis['groups'])
            omnibus.append(dict(**base, **analysis['omnibus']))
            for row in analysis['pairs']:
                common = dict(**base, **{k:row[k] for k in ['group_a','group_b','n_a','n_b']})
                ttests.append(dict(**common, **{k:v for k,v in row.items()
                                              if k.startswith('t_') or k in ['t','mean_difference','ci_low','ci_high']}))
                ks.append(dict(**common, **{k:v for k,v in row.items() if k.startswith('ks_')}))
    meta = report['meta']
    lines = ['# JHU label 四組年齡統計', '',
             f"共 {meta['n_subjects']} 人、{meta['n_labels']} 個 label；每人每個 label 一個摘要值。", '',
             '年齡分組：[50,60)、[60,70)、[70,80)、[80,∞)。', '',
             '| 年齡組 | 人數 |', '|---|---:|']
    lines += [f'| {g} | {n} |' for g,n in meta['groups'].items()]
    lines += ['', '以下是「label × 摘要方法（× 組對）」的檢定數，不是獨立神經束數。', '',
              '| 檢定 | 總數 | p < 0.05 | q < 0.05 | 無法檢定 |', '|---|---:|---:|---:|---:|']
    for name, prefix, rows in [('ANOVA','anova',omnibus),('Welch ANOVA','welch',omnibus),
                                ('Welch t-test','t',ttests),('KS','ks',ks)]:
        lines.append(f"| {name} | {len(rows)} | {sum(r[prefix+'_significant_p'] for r in rows)} | "
                     f"{sum(r[prefix+'_significant_q'] for r in rows)} | {sum(r[prefix+'_p'] is None for r in rows)} |")
    lines += ['', '## 讀取方式', '',
              '- `age_group_descriptive.csv`：各組人數、平均、標準差、中位數、四分位數。',
              '- `age_group_anova.csv`：F、自由度、p、q、η²，另列 Welch ANOVA 與 Levene。',
              '- `age_group_ttest.csv`：六種組對的 t、自由度、平均差（A−B）、95% CI、p、q。',
              '- `age_group_ks.csv`：六種組對的 D、p、q，以及重複值旗標。',
              '- `*_significant_p` 依嚴格 p<0.05；`*_significant_q` 依嚴格 q<0.05。',
              '- 無法檢定的 CSV 數值留空，JSON 為 null；原因記錄在 status。', '', '## 方法與限制', '']
    lines += ['- '+note for note in meta['notes']]
    lines += ['', f"FDR 集合：各 ANOVA 方法 {meta['fdr_omnibus_family_size']} 個；t-test 與 KS 各 {meta['fdr_pairwise_family_size']} 個。", '',
              'SciPy 方法文件：[t-test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html)、'
              '[KS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html)、'
              '[ANOVA](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f_oneway.html)。', '']
    return dict(zip(EXPORTS, [csv_text(descriptive), csv_text(omnibus), csv_text(ttests), csv_text(ks),
                              json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                              json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False), '\n'.join(lines)]))


def write_report(results):
    overview = json.loads((results/'overview.json').read_text(encoding='utf-8'))
    with np.load(results/'tract_values.npz', allow_pickle=False) as arrays:
        report = build_report(overview, arrays)
    report['meta']['source_sha256'] = {name:hashlib.sha256((results/name).read_bytes()).hexdigest()
                                     for name in ('overview.json', 'tract_values.npz')}
    for name, content in export_texts(report).items():
        (results/name).write_text(content, encoding='utf-8', newline='')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT.parents[1]/'outputs'/'coupling_dashboard')
    args = parser.parse_args()
    report = write_report(args.results)
    print(json.dumps(dict(groups=report['meta']['groups'], labels=report['meta']['n_labels']), ensure_ascii=False))
    print('Saved:', args.results.resolve()/'age_group_report.md')


if __name__ == '__main__':
    main()
