# 白質 coupling 與年齡：完整重建分析報告

分析建立時間（UTC）：2026-12-01T10:49:27.427743+00:00。本報告以本機原始 MRI 重新計算，未沿用舊 p／q 快取。

## 資料與分析單位

共 **1,064 位受試者**，年齡 **50–91 歲**；共同遮罩 **55,146 個 voxel**，保留 **50 個 JHU label**。

| 年齡組 | 人數 |
|---|---:|
| 50–60 | 471 |
| 60–70 | 341 |
| 70–80 | 209 |
| 80+ | 43 |

每人一筆區域平均值／中位數；逐 voxel 分析則在相同座標比較不同人。未把同一人的 voxel 當成獨立受試者。
共同遮罩是所有人有限且非零位置的交集，包含 JHU 未標記區。沒有重採樣、平滑、補值或刪除受試者。
年齡 CSV 有 0 個 ID 沒有對應影像；保留於設定檔稽核。

## 連續年齡回歸

`coupling = intercept65 + slope10 × ((age − 65) / 10) + error`

OLS 估計係數，HC3 異質變異穩健共變異矩陣；雙尾 p、斜率 95% CI 與平均趨勢信賴帶採標準常態近似。
Pearson r 僅描述線性相關；圖中 p／q 檢定年齡斜率。信賴帶不是個人預測區間。
逐 voxel BH-FDR 集合為 55,146 次；區域平均值／中位數合併為 100 次，兩者分開校正。

- 有限 p：55,146；常數位置：0；無法推論：0。
- voxel q < 0.05：**17,407**；正斜率 9,557，負斜率 7,850。
- 區域 × 摘要方法 q < 0.05：**64 / 100**；這不是神經束條數。

## 四組年齡檢定

傳統單因子 ANOVA 與 Welch ANOVA 比較四組平均值；median-centered Levene 檢查等變異；六種組對分別使用 Welch 雙尾 t-test 與雙樣本 KS。
每種 ANOVA 各一套 BH 家族；t-test 與 KS 各一套家族，涵蓋全部 label、平均／中位數與六組組對。未以 ANOVA 是否顯著篩選組對。
原始 p < 0.05 與校正 q < 0.05 分開報告；平均差的 95% CI 與 Levene p 未校正。Welch ANOVA 的分子、分母自由度另存於 CSV。

| 檢定 | 次數 | p < .05 | q < .05 | 無法檢定 |
|---|---:|---:|---:|---:|
| ANOVA | 100 | 62 | 57 | 0 |
| Welch ANOVA | 100 | 61 | 57 | 0 |
| Welch t-test | 600 | 248 | 188 | 0 |
| KS | 600 | 220 | 154 | 0 |

KS 組對中有重複值：2 / 600。KS 標準 p 以連續分布為前提，存在重複值時需審慎解讀。
ANOVA／t-test 比較的是個人摘要值的母體平均；KS 比較個人摘要值的分布，不是 voxel 平均 ECDF。p ≥ .05 不能證明相同。

## ECDF、盒狀圖與常態圖

- 每人的 voxel ECDF = 該人 coupling ≤ 門檻的 voxel 數 ÷ 該人該區域 voxel 數。各組曲線對受試者等權平均。
- 跨人 variance 使用 n−1，SD = sqrt(variance)；圖帶為平均 ±1 SD 並裁切於 [0,1]，不是 SEM 或 CI。JSON 保留未裁切 SD。
- voxel 門檻由完整範圍等距與 pooled quantile 聯集取樣；每個門檻的比例由完整資料計數，沒有截尾或刪除極值。
- 個人平均 coupling 盒狀圖使用線性插值分位數、1.5 IQR 鬚線，所有點均保留。累積人數比例的分母為各組人數。
- 常態 probability plot 使用 Filliben 理論分位數，PPCC r 是圖點的線性程度；不是年齡相關係數或正式常態性檢定。常數／不足三人保留原因。

## 區域年齡關聯完整表

| JHU | 區域 | 摘要 | 每10歲斜率 | 95% CI | Pearson r | p | q |
|---:|---|---|---:|---|---:|---:|---:|
| 1 | Middle cerebellar peduncle | mean | 0.00549908 | [0.000836307, 0.0101619] | 0.0763225 | 0.0208053 | 0.034107 |
| 1 | Middle cerebellar peduncle | median | 0.00463966 | [0.000517056, 0.00876226] | 0.0723534 | 0.0273993 | 0.0434909 |
| 2 | Pontine crossing tract (a part of MCP) | mean | 0.0161892 | [0.00868816, 0.0236903] | 0.136374 | 2.33589e-05 | 6.13828e-05 |
| 2 | Pontine crossing tract (a part of MCP) | median | 0.014226 | [0.00706089, 0.0213912] | 0.127652 | 9.96634e-05 | 0.00021666 |
| 3 | Genu of corpus callosum | mean | -0.00069414 | [-0.00312939, 0.00174111] | -0.0168592 | 0.576391 | 0.678107 |
| 3 | Genu of corpus callosum | median | 0.000343817 | [-0.0020378, 0.00272543] | 0.00885356 | 0.777218 | 0.826827 |
| 4 | Body of corpus callosum | mean | 0.0132872 | [0.00944274, 0.0171316] | 0.190215 | 1.25237e-11 | 1.04364e-10 |
| 4 | Body of corpus callosum | median | 0.00955984 | [0.00632261, 0.0127971] | 0.165868 | 7.12535e-09 | 3.5558e-08 |
| 5 | Splenium of corpus callosum | mean | 0.00364502 | [0.000274947, 0.00701509] | 0.0641482 | 0.0340172 | 0.0515412 |
| 5 | Splenium of corpus callosum | median | 0.00316981 | [0.000255883, 0.00608374] | 0.0643909 | 0.0330006 | 0.0507701 |
| 6 | Fornix (column and body of fornix) | mean | -0.0572062 | [-0.0644048, -0.0500077] | -0.406734 | 1.06507e-54 | 5.32534e-53 |
| 6 | Fornix (column and body of fornix) | median | -0.0565341 | [-0.063386, -0.0496822] | -0.409852 | 8.03264e-59 | 8.03264e-57 |
| 7 | Corticospinal tract R | mean | 0.0185862 | [0.0099516, 0.0272208] | 0.131346 | 2.45531e-05 | 6.13828e-05 |
| 7 | Corticospinal tract R | median | 0.0169383 | [0.00856934, 0.0253073] | 0.126685 | 7.2829e-05 | 0.00016937 |
| 8 | Corticospinal tract L | mean | 0.0131488 | [0.00581693, 0.0204807] | 0.113578 | 0.00043984 | 0.00087968 |
| 8 | Corticospinal tract L | median | 0.0126359 | [0.00609644, 0.0191754] | 0.121907 | 0.000152386 | 0.000324225 |
| 9 | Medial lemniscus R | mean | 0.00486472 | [-0.000265159, 0.0099946] | 0.059016 | 0.063076 | 0.0914146 |
| 9 | Medial lemniscus R | median | 0.00469786 | [-0.00105653, 0.0104523] | 0.0511205 | 0.109575 | 0.154331 |
| 10 | Medial lemniscus L | mean | 0.000565298 | [-0.00662777, 0.00775837] | 0.00458421 | 0.877584 | 0.91415 |
| 10 | Medial lemniscus L | median | 0.00170363 | [-0.00705244, 0.0104597] | 0.011695 | 0.70295 | 0.764934 |
| 11 | Inferior cerebellar peduncle R | mean | 0.00931211 | [0.00395189, 0.0146723] | 0.103187 | 0.000661711 | 0.00127252 |
| 11 | Inferior cerebellar peduncle R | median | 0.00765278 | [0.00381283, 0.0114927] | 0.124984 | 9.38052e-05 | 0.000208456 |
| 12 | Inferior cerebellar peduncle L | mean | -0.0023621 | [-0.00590335, 0.00117915] | -0.0387152 | 0.191097 | 0.258239 |
| 12 | Inferior cerebellar peduncle L | median | -0.000761251 | [-0.00416668, 0.00264418] | -0.0130462 | 0.661292 | 0.734768 |
| 13 | Superior cerebellar peduncle R | mean | 0.0214319 | [0.0136753, 0.0291885] | 0.163198 | 6.11261e-08 | 2.351e-07 |
| 13 | Superior cerebellar peduncle R | median | 0.0204825 | [0.0129508, 0.0280142] | 0.165089 | 9.81397e-08 | 3.50499e-07 |
| 14 | Superior cerebellar peduncle L | mean | 0.0163222 | [0.00938039, 0.0232641] | 0.142718 | 4.05722e-06 | 1.22946e-05 |
| 14 | Superior cerebellar peduncle L | median | 0.0174408 | [0.010664, 0.0242176] | 0.154101 | 4.55482e-07 | 1.51827e-06 |
| 15 | Cerebral peduncle R | mean | -0.00257837 | [-0.00735178, 0.00219504] | -0.0308619 | 0.289745 | 0.35771 |
| 15 | Cerebral peduncle R | median | -0.00241478 | [-0.00676311, 0.00193354] | -0.0316522 | 0.276401 | 0.352831 |
| 16 | Cerebral peduncle L | mean | 0.0134913 | [0.00358045, 0.0234021] | 0.0925009 | 0.0076297 | 0.0131546 |
| 16 | Cerebral peduncle L | median | 0.0101531 | [0.00160907, 0.0186972] | 0.0793148 | 0.019855 | 0.0330916 |
| 17 | Anterior limb of internal capsule R | mean | 0.0131968 | [0.00923484, 0.0171588] | 0.195178 | 6.64859e-11 | 4.74899e-10 |
| 17 | Anterior limb of internal capsule R | median | 0.0120822 | [0.00836944, 0.015795] | 0.194819 | 1.79234e-10 | 1.15063e-09 |
| 18 | Anterior limb of internal capsule L | mean | 0.00128753 | [-0.00380259, 0.00637765] | 0.0141502 | 0.620058 | 0.704611 |
| 18 | Anterior limb of internal capsule L | median | 0.000149453 | [-0.00450224, 0.00480114] | 0.00181613 | 0.949789 | 0.959383 |
| 19 | Posterior limb of internal capsule R | mean | -0.00657095 | [-0.0113094, -0.00183248] | -0.0796927 | 0.00656923 | 0.0117308 |
| 19 | Posterior limb of internal capsule R | median | -0.00263217 | [-0.00739505, 0.0021307] | -0.0320195 | 0.278737 | 0.352831 |
| 20 | Posterior limb of internal capsule L | mean | -0.0136669 | [-0.0210589, -0.00627494] | -0.106851 | 0.000290367 | 0.000604932 |
| 20 | Posterior limb of internal capsule L | median | -0.0105703 | [-0.0171255, -0.00401511] | -0.0927384 | 0.00157523 | 0.00297213 |
| 21 | Retrolenticular part of internal capsule R | mean | 0.00863262 | [0.00551069, 0.0117546] | 0.159641 | 5.97333e-08 | 2.351e-07 |
| 21 | Retrolenticular part of internal capsule R | median | 0.00597861 | [0.00300951, 0.00894772] | 0.115006 | 7.92695e-05 | 0.000180158 |
| 22 | Retrolenticular part of internal capsule L | mean | 0.00149289 | [-0.00405648, 0.00704226] | 0.0159413 | 0.598007 | 0.687364 |
| 22 | Retrolenticular part of internal capsule L | median | 0.000362882 | [-0.00515926, 0.00588502] | 0.00391113 | 0.897518 | 0.915835 |
| 23 | Anterior corona radiata R | mean | 0.0140376 | [0.0103809, 0.0176943] | 0.235905 | 5.30987e-14 | 4.82716e-13 |
| 23 | Anterior corona radiata R | median | 0.00713865 | [0.00397466, 0.0103026] | 0.146798 | 9.77444e-06 | 2.7927e-05 |
| 24 | Anterior corona radiata L | mean | 0.0103511 | [0.00702067, 0.0136814] | 0.185227 | 1.11721e-09 | 6.57182e-09 |
| 24 | Anterior corona radiata L | median | 0.00586657 | [0.00327142, 0.00846172] | 0.135378 | 9.3937e-06 | 2.76285e-05 |
| 25 | Superior corona radiata R | mean | 0.00931435 | [0.00645027, 0.0121784] | 0.193368 | 1.84101e-10 | 1.15063e-09 |
| 25 | Superior corona radiata R | median | 0.0081098 | [0.00574987, 0.0104697] | 0.200173 | 1.63552e-11 | 1.2581e-10 |
| 26 | Superior corona radiata L | mean | -0.00283437 | [-0.00581356, 0.000144819] | -0.0570727 | 0.0622249 | 0.0914146 |
| 26 | Superior corona radiata L | median | -0.00315788 | [-0.00595332, -0.000362433] | -0.0675092 | 0.0268236 | 0.0432638 |
| 27 | Posterior corona radiata R | mean | 0.0165373 | [0.0133016, 0.0197729] | 0.308152 | 1.27862e-23 | 3.19655e-22 |
| 27 | Posterior corona radiata R | median | 0.015868 | [0.0127736, 0.0189623] | 0.296364 | 9.11437e-24 | 3.03812e-22 |
| 28 | Posterior corona radiata L | mean | 0.0214272 | [0.0171805, 0.0256739] | 0.302915 | 4.63879e-23 | 9.27758e-22 |
| 28 | Posterior corona radiata L | median | 0.0191547 | [0.0152211, 0.0230884] | 0.289541 | 1.37456e-21 | 2.29094e-20 |
| 29 | Posterior thalamic radiation (include optic radiation) R | mean | 0.00120989 | [-0.00419749, 0.00661727] | 0.0130047 | 0.660997 | 0.734768 |
| 29 | Posterior thalamic radiation (include optic radiation) R | median | 0.000482 | [-0.00446827, 0.00543227] | 0.00566926 | 0.848652 | 0.893318 |
| 30 | Posterior thalamic radiation (include optic radiation) L | mean | 0.00494271 | [-0.000925755, 0.0108112] | 0.048246 | 0.0987839 | 0.14112 |
| 30 | Posterior thalamic radiation (include optic radiation) L | median | 0.00532894 | [0.00019798, 0.0104599] | 0.0590371 | 0.0417916 | 0.0623755 |
| 31 | Sagittal stratum (include inferior longitidinal fasciculus and inferior fronto-occipital fasciculus) R | mean | 0.0123682 | [0.00749065, 0.0172457] | 0.169295 | 6.69577e-07 | 2.15992e-06 |
| 31 | Sagittal stratum (include inferior longitidinal fasciculus and inferior fronto-occipital fasciculus) R | median | 0.00908346 | [0.00474454, 0.0134224] | 0.138648 | 4.07554e-05 | 9.94034e-05 |
| 32 | Sagittal stratum (include inferior longitidinal fasciculus and inferior fronto-occipital fasciculus) L | mean | 0.0108497 | [0.0049299, 0.0167694] | 0.111227 | 0.000327902 | 0.000669187 |
| 32 | Sagittal stratum (include inferior longitidinal fasciculus and inferior fronto-occipital fasciculus) L | median | 0.00846753 | [0.00300999, 0.0139251] | 0.0948625 | 0.0023584 | 0.00436741 |
| 33 | External capsule R | mean | 0.00261201 | [-0.000922648, 0.00614668] | 0.0427695 | 0.147517 | 0.202078 |
| 33 | External capsule R | median | 0.000844137 | [-0.00220181, 0.00389008] | 0.0163065 | 0.58701 | 0.68257 |
| 34 | External capsule L | mean | 0.00545482 | [0.00149491, 0.00941472] | 0.0796222 | 0.00693655 | 0.0121694 |
| 34 | External capsule L | median | 0.00437931 | [0.000748003, 0.00801062] | 0.0697952 | 0.0180939 | 0.0306676 |
| 35 | Cingulum (cingulate gyrus) R | mean | -0.0291634 | [-0.0364799, -0.0218468] | -0.228292 | 5.61397e-15 | 5.61397e-14 |
| 35 | Cingulum (cingulate gyrus) R | median | -0.0291296 | [-0.0359581, -0.0223012] | -0.242764 | 6.2168e-17 | 8.88115e-16 |
| 36 | Cingulum (cingulate gyrus) L | mean | -0.0181192 | [-0.0239995, -0.0122388] | -0.179059 | 1.54853e-09 | 8.15015e-09 |
| 36 | Cingulum (cingulate gyrus) L | median | -0.0144861 | [-0.0197287, -0.00924344] | -0.163611 | 6.1069e-08 | 2.351e-07 |
| 37 | Cingulum (hippocampus) R | mean | 0.00190708 | [-0.00149927, 0.00531343] | 0.0326504 | 0.272507 | 0.352831 |
| 37 | Cingulum (hippocampus) R | median | 0.00506781 | [0.00161474, 0.00852088] | 0.0859223 | 0.00402124 | 0.00731135 |
| 38 | Cingulum (hippocampus) L | mean | 0.000257149 | [-0.00357827, 0.00409256] | 0.003885 | 0.895453 | 0.915835 |
| 38 | Cingulum (hippocampus) L | median | 0.00162058 | [-0.00190113, 0.00514228] | 0.0262463 | 0.367103 | 0.447686 |
| 39 | Fornix (cres) / Stria terminalis (can not be resolved with current resolution) R | mean | -0.00198035 | [-0.00535093, 0.00139023] | -0.0361497 | 0.249502 | 0.328293 |
| 39 | Fornix (cres) / Stria terminalis (can not be resolved with current resolution) R | median | -0.00238059 | [-0.00555077, 0.00078959] | -0.046704 | 0.141075 | 0.195937 |
| 40 | Fornix (cres) / Stria terminalis (can not be resolved with current resolution) L | mean | 0.00177728 | [-0.0042052, 0.00775976] | 0.0182776 | 0.560387 | 0.671177 |
| 40 | Fornix (cres) / Stria terminalis (can not be resolved with current resolution) L | median | 0.002975 | [-0.00246303, 0.00841303] | 0.0335488 | 0.283611 | 0.354513 |
| 41 | Superior longitudinal fasciculus R | mean | 0.0137024 | [0.00840777, 0.018997] | 0.148831 | 3.92944e-07 | 1.35498e-06 |
| 41 | Superior longitudinal fasciculus R | median | 0.0132237 | [0.00873967, 0.0177077] | 0.169917 | 7.46718e-09 | 3.5558e-08 |
| 42 | Superior longitudinal fasciculus L | mean | 0.0101361 | [0.00434352, 0.0159287] | 0.101743 | 0.000604419 | 0.00118513 |
| 42 | Superior longitudinal fasciculus L | median | 0.0103936 | [0.00557058, 0.0152167] | 0.124291 | 2.40318e-05 | 6.13828e-05 |
| 43 | Superior fronto-occipital fasciculus (could be a part of anterior internal capsule) R | mean | -0.0183796 | [-0.0265544, -0.0102048] | -0.141264 | 1.04996e-05 | 2.91657e-05 |
| 43 | Superior fronto-occipital fasciculus (could be a part of anterior internal capsule) R | median | -0.0154848 | [-0.022905, -0.00806449] | -0.129213 | 4.31213e-05 | 0.00010267 |
| 44 | Superior fronto-occipital fasciculus (could be a part of anterior internal capsule) L | mean | -0.0291277 | [-0.0360665, -0.0221888] | -0.231563 | 1.91226e-16 | 2.39033e-15 |
| 44 | Superior fronto-occipital fasciculus (could be a part of anterior internal capsule) L | median | -0.0263392 | [-0.0327515, -0.019927] | -0.227004 | 8.2229e-16 | 9.13656e-15 |
| 45 | Inferior fronto-occipital fasciculus R | mean | 0.00198936 | [-0.00476553, 0.00874425] | 0.0184493 | 0.563789 | 0.671177 |
| 45 | Inferior fronto-occipital fasciculus R | median | -0.00112496 | [-0.00692302, 0.00467311] | -0.0118582 | 0.703739 | 0.764934 |
| 46 | Inferior fronto-occipital fasciculus L | mean | 0.00564848 | [0.000527557, 0.0107694] | 0.0640126 | 0.0306275 | 0.0478554 |
| 46 | Inferior fronto-occipital fasciculus L | median | 0.00295682 | [-0.00183697, 0.0077506] | 0.0356204 | 0.226697 | 0.302263 |
| 47 | Uncinate fasciculus R | mean | 0.000386914 | [-0.0147243, 0.0154981] | 0.00159313 | 0.959976 | 0.959976 |
| 47 | Uncinate fasciculus R | median | -0.00198744 | [-0.0154676, 0.0114927] | -0.00926036 | 0.772607 | 0.826827 |
| 48 | Uncinate fasciculus L | mean | 0.0267116 | [0.0180457, 0.0353774] | 0.17426 | 1.52788e-09 | 8.15015e-09 |
| 48 | Uncinate fasciculus L | median | 0.0231355 | [0.0152648, 0.0310063] | 0.167782 | 8.3518e-09 | 3.79627e-08 |
| 49 | Tapetum R | mean | -0.0131132 | [-0.019016, -0.00721045] | -0.126361 | 1.33593e-05 | 3.61063e-05 |
| 49 | Tapetum R | median | -0.0132251 | [-0.0186109, -0.00783935] | -0.141782 | 1.48809e-06 | 4.65028e-06 |
| 50 | Tapetum L | mean | 0.0125705 | [0.00795911, 0.0171819] | 0.172859 | 9.15255e-08 | 3.38983e-07 |
| 50 | Tapetum L | median | 0.0127667 | [0.00819978, 0.0173335] | 0.176457 | 4.27603e-08 | 1.85915e-07 |

## 可重現性與驗證

- 每份 MRI 均檢查 shape、affine 與有編碼的 qform／sform；檢查 subject ID 唯一、年齡配對及跨檔案 ID 順序。
- float64 保存 coupling；區域摘要、圖表及回歸共用同一份矩陣。
- 來源 MRI／CSV／圖譜／XML 與程式版本雜湊保存在 manifest／settings。兩次影像讀取之間驗證來源未變。
- 輸出包含 SHA256 manifest；服務啟動時核對檔案，從 voxel 矩陣重算全部區域摘要、回歸／HC3 與 BH。驗證失敗時不提供結果。
- 自動測試使用獨立矩陣 HC3、Welch 公式與 BH 參考值，另檢查錯置／竄改快取與合成 NIfTI 到 API 的流程。

## 研究限制

未控制性別、頭動、站點、疾病或其他共變項。共同有效範圍不代表組織純度或配準正確，也無法分辨真零和缺失填零。線性模型未檢查非線性年齡型態；HC3 不會消除極端值或解決個體不獨立問題。
這是全體資料的橫斷面探索分析，不能推論因果、同一人隨年齡的改變或獨立測試集 brain-age prediction 表現。FDR 控制依所宣告家族及其適用的相依條件解讀。

## 輸出與重跑

- `tract_age_associations.csv`／`voxel_age_associations.csv`：完整年齡回歸與狀態。
- `age_group_*.csv`／`age_group_report.md`：各組描述統計與所有分齡檢定。
- `normal_qq_summary.csv`、`diagnostics/label_XX.json`：每區域／摘要／年齡組 Q–Q 與 ECDF、SD、variance。
- `plots/`：回歸與 Q–Q、個人平均值盒狀圖／ECDF、voxel ECDF 與 variance；`subject_mean_plots.zip`：全部區域的個人平均圖與 CSV。
- `*.nii`：斜率、Pearson r、p、q、顯著遮罩、平均 coupling、有效人數、共同遮罩與圖譜；除二元遮罩外，範圍外均為 NaN。
- `analysis_settings.json`、`subject_manifest.csv`、`validation_manifest.json`：來源、方法、版本、雜湊與一致性檢查。

```powershell
python src/build_coupling_dashboard.py --output-dir outputs/coupling_dashboard_new
python src/serve_coupling_dashboard.py --results outputs/coupling_dashboard_new --open
```

重建時請使用不存在或空的輸出資料夾，避免混用舊結果。個別受試者資料留在本機 `outputs/`，不加入 Git。

方法文件：[SciPy t-test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html)、[ANOVA](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f_oneway.html)、[KS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html)、[probplot](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.probplot.html)。
