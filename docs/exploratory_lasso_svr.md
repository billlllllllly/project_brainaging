# 各神經束 LASSO 特徵選擇與 PCA-SVR 比較

## 分析目的

逐條 JHU 神經束使用 LASSO 從原始 voxel coupling 中選出稀疏特徵，再以 RBF-SVR 預測年齡。每束各自訓練；報告另以同一資料、同一切分、同樣 SVR 設定建立 PCA-SVR 基準。

## 特徵數與 50% 資訊量基準

PCA 僅用訓練集估計缺失補值、標準化及主成分，選取累積解釋變異首次達到 50% 的最少主成分數。LASSO 使用訓練集年齡監督建立 alpha path；對每個非零係數 voxel 集合，計算其在標準化訓練 voxel 矩陣張成空間中可保留的總變異比例，選擇最接近 50% 的集合，差距相同時選特徵較少者。這使輸入資訊量以訓練集 voxel 變異作可比較近似，並非保證與 PCA 相同的預測資訊或年齡解釋變異。平均每束選取 **30.4 個 voxel**。

LASSO alpha 從 alpha-max 到 alpha-max × 0.001 取 36 個對數間距候選值，再依 50% 變異覆蓋目標選擇。alpha 是依這個資訊量目標決定，沒有用 validation 調參，也不是交叉驗證挑出的預測最佳 alpha。

## 資料切分與模型

- 1,064 位受試者；stratified 80/20，固定 random_state=42，年齡層 50–59、60–69、70–79、80+。
- 前處理僅用 training：0/非有限值視為缺失；欄位平均補值、sample-SD 標準化；少於 2 個有效值或常數欄位排除。
- 本文將 20% 保留樣本稱為 validation；該 split 與原 PCA-SVR 分組相同，而且曾在先前分析中查看，非獨立驗證集。
- PCA 與 LASSO 都使用 SVR RBF、C=10、epsilon=1 年、gamma=scale；輸入另以 training-only StandardScaler 標準化。
- Training MAE 是模型訓練資料上的誤差，會偏樂觀；validation MAE 是較合適的泛化參考。

## PCA 與 LASSO 的 MAE 比較

下圖逐條比較 training 與 validation MAE；左側 training MAE 是 in-sample，右側 validation MAE 來自保留樣本。

![各神經束的 PCA/LASSO training 與 validation MAE 比較](figures/lasso_svr/mae_comparison_training_validation.jpg)

## 各神經束結果

每張圖以四格呈現 PCA/LASSO × training/validation 的實際年齡與預測年齡，含 y=x 參考線、OLS 描述線及 training 年齡中位數 baseline。各格標出 MAE 與 R²。

| Label | 神經束 | PCA train MAE | LASSO train MAE | PCA validation MAE | LASSO validation MAE | PCA PCs | LASSO features | LASSO variance coverage | 圖 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 5 | [Splenium of corpus callosum](figures/lasso_svr/label_05_lasso_svr.jpg) | 3.330 | 2.229 | 5.709 | 5.383 | 18 | 65 | 48.1% | [圖](figures/lasso_svr/label_05_lasso_svr.jpg) |
| 4 | [Body of corpus callosum](figures/lasso_svr/label_04_lasso_svr.jpg) | 2.995 | 2.205 | 5.527 | 5.431 | 24 | 74 | 47.4% | [圖](figures/lasso_svr/label_04_lasso_svr.jpg) |
| 39 | [Fornix (cres) / Stria terminalis (can not be resolved with current resolution) R](figures/lasso_svr/label_39_lasso_svr.jpg) | 4.330 | 3.514 | 5.696 | 5.678 | 9 | 25 | 50.0% | [圖](figures/lasso_svr/label_39_lasso_svr.jpg) |
| 27 | [Posterior corona radiata R](figures/lasso_svr/label_27_lasso_svr.jpg) | 3.806 | 2.936 | 6.152 | 5.801 | 14 | 40 | 49.6% | [圖](figures/lasso_svr/label_27_lasso_svr.jpg) |
| 50 | [Tapetum L](figures/lasso_svr/label_50_lasso_svr.jpg) | 5.668 | 4.799 | 6.332 | 5.828 | 4 | 11 | 49.7% | [圖](figures/lasso_svr/label_50_lasso_svr.jpg) |
| 3 | [Genu of corpus callosum](figures/lasso_svr/label_03_lasso_svr.jpg) | 3.558 | 2.545 | 5.839 | 5.850 | 19 | 59 | 47.4% | [圖](figures/lasso_svr/label_03_lasso_svr.jpg) |
| 6 | [Fornix (column and body of fornix)](figures/lasso_svr/label_06_lasso_svr.jpg) | 5.541 | 4.709 | 6.111 | 5.862 | 4 | 13 | 50.9% | [圖](figures/lasso_svr/label_06_lasso_svr.jpg) |
| 17 | [Anterior limb of internal capsule R](figures/lasso_svr/label_17_lasso_svr.jpg) | 4.736 | 3.568 | 6.529 | 6.087 | 9 | 28 | 50.4% | [圖](figures/lasso_svr/label_17_lasso_svr.jpg) |
| 30 | [Posterior thalamic radiation (include optic radiation) L](figures/lasso_svr/label_30_lasso_svr.jpg) | 4.966 | 3.276 | 6.367 | 6.096 | 9 | 36 | 50.5% | [圖](figures/lasso_svr/label_30_lasso_svr.jpg) |
| 41 | [Superior longitudinal fasciculus R](figures/lasso_svr/label_41_lasso_svr.jpg) | 4.030 | 2.931 | 6.528 | 6.111 | 16 | 52 | 46.9% | [圖](figures/lasso_svr/label_41_lasso_svr.jpg) |
| 42 | [Superior longitudinal fasciculus L](figures/lasso_svr/label_42_lasso_svr.jpg) | 3.767 | 2.499 | 6.688 | 6.118 | 17 | 64 | 53.4% | [圖](figures/lasso_svr/label_42_lasso_svr.jpg) |
| 19 | [Posterior limb of internal capsule R](figures/lasso_svr/label_19_lasso_svr.jpg) | 5.701 | 4.080 | 6.064 | 6.119 | 4 | 19 | 47.1% | [圖](figures/lasso_svr/label_19_lasso_svr.jpg) |
| 40 | [Fornix (cres) / Stria terminalis (can not be resolved with current resolution) L](figures/lasso_svr/label_40_lasso_svr.jpg) | 5.809 | 4.201 | 6.947 | 6.208 | 6 | 16 | 50.3% | [圖](figures/lasso_svr/label_40_lasso_svr.jpg) |
| 33 | [External capsule R](figures/lasso_svr/label_33_lasso_svr.jpg) | 3.994 | 2.906 | 6.612 | 6.231 | 13 | 47 | 51.7% | [圖](figures/lasso_svr/label_33_lasso_svr.jpg) |
| 34 | [External capsule L](figures/lasso_svr/label_34_lasso_svr.jpg) | 4.701 | 3.517 | 6.602 | 6.233 | 11 | 40 | 52.6% | [圖](figures/lasso_svr/label_34_lasso_svr.jpg) |
| 32 | [Sagittal stratum (include inferior longitidinal fasciculus and inferior fronto-occipital fasciculus) L](figures/lasso_svr/label_32_lasso_svr.jpg) | 5.488 | 4.076 | 7.009 | 6.252 | 8 | 24 | 47.3% | [圖](figures/lasso_svr/label_32_lasso_svr.jpg) |
| 36 | [Cingulum (cingulate gyrus) L](figures/lasso_svr/label_36_lasso_svr.jpg) | 4.121 | 3.112 | 6.029 | 6.259 | 16 | 50 | 51.9% | [圖](figures/lasso_svr/label_36_lasso_svr.jpg) |
| 23 | [Anterior corona radiata R](figures/lasso_svr/label_23_lasso_svr.jpg) | 4.089 | 3.268 | 6.360 | 6.268 | 14 | 40 | 49.5% | [圖](figures/lasso_svr/label_23_lasso_svr.jpg) |
| 21 | [Retrolenticular part of internal capsule R](figures/lasso_svr/label_21_lasso_svr.jpg) | 4.548 | 3.444 | 6.352 | 6.335 | 10 | 26 | 48.6% | [圖](figures/lasso_svr/label_21_lasso_svr.jpg) |
| 29 | [Posterior thalamic radiation (include optic radiation) R](figures/lasso_svr/label_29_lasso_svr.jpg) | 4.529 | 3.494 | 6.249 | 6.423 | 10 | 31 | 47.4% | [圖](figures/lasso_svr/label_29_lasso_svr.jpg) |
| 24 | [Anterior corona radiata L](figures/lasso_svr/label_24_lasso_svr.jpg) | 3.876 | 2.935 | 6.415 | 6.431 | 18 | 59 | 52.2% | [圖](figures/lasso_svr/label_24_lasso_svr.jpg) |
| 26 | [Superior corona radiata L](figures/lasso_svr/label_26_lasso_svr.jpg) | 3.993 | 2.942 | 6.357 | 6.482 | 16 | 50 | 50.4% | [圖](figures/lasso_svr/label_26_lasso_svr.jpg) |
| 44 | [Superior fronto-occipital fasciculus (could be a part of anterior internal capsule) L](figures/lasso_svr/label_44_lasso_svr.jpg) | 6.342 | 5.466 | 6.776 | 6.487 | 3 | 7 | 46.3% | [圖](figures/lasso_svr/label_44_lasso_svr.jpg) |
| 16 | [Cerebral peduncle L](figures/lasso_svr/label_16_lasso_svr.jpg) | 5.685 | 4.140 | 7.047 | 6.493 | 7 | 23 | 51.4% | [圖](figures/lasso_svr/label_16_lasso_svr.jpg) |
| 28 | [Posterior corona radiata L](figures/lasso_svr/label_28_lasso_svr.jpg) | 4.767 | 3.612 | 7.012 | 6.493 | 9 | 32 | 49.1% | [圖](figures/lasso_svr/label_28_lasso_svr.jpg) |
| 37 | [Cingulum (hippocampus) R](figures/lasso_svr/label_37_lasso_svr.jpg) | 4.376 | 3.403 | 7.009 | 6.502 | 13 | 32 | 48.2% | [圖](figures/lasso_svr/label_37_lasso_svr.jpg) |
| 31 | [Sagittal stratum (include inferior longitidinal fasciculus and inferior fronto-occipital fasciculus) R](figures/lasso_svr/label_31_lasso_svr.jpg) | 5.091 | 3.820 | 7.046 | 6.507 | 9 | 26 | 47.6% | [圖](figures/lasso_svr/label_31_lasso_svr.jpg) |
| 25 | [Superior corona radiata R](figures/lasso_svr/label_25_lasso_svr.jpg) | 3.738 | 2.873 | 6.418 | 6.523 | 18 | 57 | 47.5% | [圖](figures/lasso_svr/label_25_lasso_svr.jpg) |
| 22 | [Retrolenticular part of internal capsule L](figures/lasso_svr/label_22_lasso_svr.jpg) | 6.536 | 4.618 | 7.376 | 6.599 | 3 | 14 | 48.3% | [圖](figures/lasso_svr/label_22_lasso_svr.jpg) |
| 11 | [Inferior cerebellar peduncle R](figures/lasso_svr/label_11_lasso_svr.jpg) | 5.400 | 4.350 | 7.110 | 6.603 | 7 | 17 | 49.8% | [圖](figures/lasso_svr/label_11_lasso_svr.jpg) |
| 13 | [Superior cerebellar peduncle R](figures/lasso_svr/label_13_lasso_svr.jpg) | 5.994 | 4.917 | 6.986 | 6.637 | 5 | 14 | 50.9% | [圖](figures/lasso_svr/label_13_lasso_svr.jpg) |
| 1 | [Middle cerebellar peduncle](figures/lasso_svr/label_01_lasso_svr.jpg) | 3.254 | 2.145 | 6.667 | 6.681 | 38 | 124 | 50.2% | [圖](figures/lasso_svr/label_01_lasso_svr.jpg) |
| 12 | [Inferior cerebellar peduncle L](figures/lasso_svr/label_12_lasso_svr.jpg) | 6.075 | 4.617 | 7.016 | 6.681 | 5 | 16 | 48.7% | [圖](figures/lasso_svr/label_12_lasso_svr.jpg) |
| 35 | [Cingulum (cingulate gyrus) R](figures/lasso_svr/label_35_lasso_svr.jpg) | 4.643 | 3.503 | 6.902 | 6.683 | 12 | 40 | 49.1% | [圖](figures/lasso_svr/label_35_lasso_svr.jpg) |
| 18 | [Anterior limb of internal capsule L](figures/lasso_svr/label_18_lasso_svr.jpg) | 5.350 | 4.008 | 6.860 | 6.687 | 8 | 26 | 51.0% | [圖](figures/lasso_svr/label_18_lasso_svr.jpg) |
| 46 | [Inferior fronto-occipital fasciculus L](figures/lasso_svr/label_46_lasso_svr.jpg) | 5.599 | 4.135 | 6.826 | 6.692 | 7 | 21 | 52.5% | [圖](figures/lasso_svr/label_46_lasso_svr.jpg) |
| 15 | [Cerebral peduncle R](figures/lasso_svr/label_15_lasso_svr.jpg) | 5.054 | 3.816 | 7.154 | 6.725 | 9 | 25 | 46.2% | [圖](figures/lasso_svr/label_15_lasso_svr.jpg) |
| 45 | [Inferior fronto-occipital fasciculus R](figures/lasso_svr/label_45_lasso_svr.jpg) | 5.277 | 4.137 | 7.241 | 6.758 | 8 | 22 | 47.3% | [圖](figures/lasso_svr/label_45_lasso_svr.jpg) |
| 8 | [Corticospinal tract L](figures/lasso_svr/label_08_lasso_svr.jpg) | 5.617 | 4.485 | 7.106 | 6.813 | 8 | 22 | 52.4% | [圖](figures/lasso_svr/label_08_lasso_svr.jpg) |
| 38 | [Cingulum (hippocampus) L](figures/lasso_svr/label_38_lasso_svr.jpg) | 4.965 | 4.124 | 7.034 | 6.820 | 12 | 24 | 46.1% | [圖](figures/lasso_svr/label_38_lasso_svr.jpg) |
| 49 | [Tapetum R](figures/lasso_svr/label_49_lasso_svr.jpg) | 6.172 | 5.338 | 7.126 | 6.849 | 4 | 11 | 50.6% | [圖](figures/lasso_svr/label_49_lasso_svr.jpg) |
| 7 | [Corticospinal tract R](figures/lasso_svr/label_07_lasso_svr.jpg) | 5.574 | 4.581 | 7.078 | 6.938 | 7 | 18 | 47.7% | [圖](figures/lasso_svr/label_07_lasso_svr.jpg) |
| 2 | [Pontine crossing tract (a part of MCP)](figures/lasso_svr/label_02_lasso_svr.jpg) | 5.524 | 4.845 | 7.032 | 6.953 | 7 | 14 | 45.3% | [圖](figures/lasso_svr/label_02_lasso_svr.jpg) |
| 48 | [Uncinate fasciculus L](figures/lasso_svr/label_48_lasso_svr.jpg) | 6.383 | 5.811 | 6.978 | 6.975 | 3 | 7 | 52.3% | [圖](figures/lasso_svr/label_48_lasso_svr.jpg) |
| 43 | [Superior fronto-occipital fasciculus (could be a part of anterior internal capsule) R](figures/lasso_svr/label_43_lasso_svr.jpg) | 6.541 | 5.615 | 6.828 | 7.015 | 3 | 8 | 50.8% | [圖](figures/lasso_svr/label_43_lasso_svr.jpg) |
| 10 | [Medial lemniscus L](figures/lasso_svr/label_10_lasso_svr.jpg) | 6.838 | 6.049 | 6.901 | 7.063 | 2 | 6 | 50.1% | [圖](figures/lasso_svr/label_10_lasso_svr.jpg) |
| 14 | [Superior cerebellar peduncle L](figures/lasso_svr/label_14_lasso_svr.jpg) | 6.141 | 5.087 | 6.896 | 7.070 | 5 | 15 | 44.6% | [圖](figures/lasso_svr/label_14_lasso_svr.jpg) |
| 47 | [Uncinate fasciculus R](figures/lasso_svr/label_47_lasso_svr.jpg) | 6.801 | 6.166 | 7.029 | 7.076 | 2 | 6 | 49.9% | [圖](figures/lasso_svr/label_47_lasso_svr.jpg) |
| 9 | [Medial lemniscus R](figures/lasso_svr/label_09_lasso_svr.jpg) | 6.618 | 5.727 | 6.861 | 7.155 | 3 | 7 | 47.2% | [圖](figures/lasso_svr/label_09_lasso_svr.jpg) |
| 20 | [Posterior limb of internal capsule L](figures/lasso_svr/label_20_lasso_svr.jpg) | 6.038 | 4.477 | 7.121 | 7.243 | 5 | 17 | 50.4% | [圖](figures/lasso_svr/label_20_lasso_svr.jpg) |

完整 subject-level prediction、年齡組結果及每束選取 voxel 清單留在本機 `outputs/exploratory_lasso_label_svr/`，不放進網頁。

## 重繪圖表

```powershell
python src/exploratory_lasso_label_svr.py --plot-only
```

預設讀取 `outputs/exploratory_lasso_label_svr/predictions.csv` 重算 split-wise 指標、繪製圖表並更新本報告；不重新執行 LASSO/PCA。
