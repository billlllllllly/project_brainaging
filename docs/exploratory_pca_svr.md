# 前 20% 顯著 voxel PCA → SVR：第一次 exploratory experiment

本實驗依要求沿用原本 full-cohort top-20% voxel PCA 的方法，先觀察
PC1–PC3 能否預測 chronological age。原輸出只保留圖片，沒有 numerical
scores，因此使用原有函式重新計算，不從圖片估讀座標。

## Interpretation

**這不是 independent validation。** Voxel selection 使用全體 subjects 的
age，imputation、voxel standardization 與 PCA 也使用全體 subjects。
Evaluation subjects 僅在後面的 PC-score scaling 與 SVR fitting 階段被排除。
因此 evaluation errors 可能偏樂觀，不應當作可泛化的 brain-age accuracy。
沒有對 evaluation subjects 的 age 做 prediction bias correction。

## 固定的 experiment settings

- 原始 features：每位 subject 的 individual voxel consistency values。
- 範圍：JHU labels 1–50；四組 Welch ANOVA，依全 atlas BH q-value 選前 20%。
- 呼叫既有 `rank_voxels`、`select_top`、`fit_pca`；保留原本 mean imputation、
  sample-SD standardization、exact economy SVD 與 sign convention。
- SVR inputs：PC1、PC2、PC3 scores。
- 一次 80% training / 20% evaluation split，random seed 42，依
  50–59、60–69、70–79、80+ 分層。沒有重挑 split。
- PC scores 的 StandardScaler 只 fit training subjects。
- 固定 RBF SVR：C=10、epsilon=1 year、gamma="scale"；沒有 hyperparameter search。
- Baseline：只用 training subjects 的 median age 預測所有 evaluation subjects。
- Metrics：MAE、RMSE、R²、mean signed error；另列各 age group 的 evaluation errors。

## 執行與 outputs

本次共有 1,064 subjects（50–91 years），21,113 個 eligible voxels 中選出
4,223 個；前三個 PCs 的 explained variance 分別為 13.2105%、3.8205%、
2.0687%，與前次文件的四捨五入結果一致。沒有發生 memory error 或 overflow。

| Evaluation metric（213 subjects；training 851） | SVR | Median-age baseline |
| --- | ---: | ---: |
| MAE（years） | 5.4499 | 6.9343 |
| RMSE（years） | 6.9967 | 8.8347 |
| R² | 0.3538 | -0.0304 |

Baseline 固定預測 training median age = 61。SVR training MAE = 5.1412 years。
相對 baseline，evaluation MAE 減少 1.4843 years（約 21.4%）。

![前 20% 顯著 voxel PCA（PC1–PC3）的 exploratory SVR：evaluation subjects 的 predicted age 與 prediction errors](figures/exploratory_svr.jpg)

左圖比較 213 位 evaluation subjects 的 chronological age 與 predicted age；
黑色虛線表示 perfect prediction，灰色水平點線為 median-age baseline（61 歲）。
紅色實線為這 213 位 subjects 的 OLS linear regression line，以 chronological age
為 x、predicted age 為 y；equation 顯示在 legend。這條線僅描述 evaluation
predictions 的趨勢，沒有用來重新 training 或修正 SVR predictions。
右圖顯示 predicted age − chronological age，正值為高估、負值為低估。
可觀察到較年輕 subjects 偏向高估、較年長 subjects 偏向低估。
本圖沿用 full-cohort voxel selection 與 PCA，因此仍屬 exploratory result。

| Evaluation age group | n | SVR MAE（years） | Mean signed error（predicted − actual，years） |
| --- | ---: | ---: | ---: |
| 50–59 | 94 | 4.5293 | +4.1254 |
| 60–69 | 68 | 4.6528 | -1.6885 |
| 70–79 | 42 | 7.4217 | -6.9803 |
| 80+ | 9 | 11.8866 | -11.8866 |

Model 有高估較年輕 subjects、低估較年長 subjects 的傾向。80+ evaluation
僅 9 人，該組結果不穩定。這次沒有比較其他 PC counts、kernels 或
hyperparameters，因此不能據此判定 PC1–PC3 是最佳 features。

既有 `test_voxel_top_pca.py` 的 5 個 tests 通過。另核對 prediction records
的 subject uniqueness、split、metrics 與 training-only score scaling。

先安裝專案 `requirements.txt`，在 repository root 執行：

```powershell
python src/exploratory_pca_svr.py
```

若只要依已保存的 predictions 更新圖，不重新計算 PCA 或 training SVR：

```powershell
python src/exploratory_pca_svr.py --plot-only
```

Outputs 存於 `outputs/exploratory_top20_pca_svr/`，不覆蓋原本 PCA 圖片：

| File | 內容 |
| --- | --- |
| `full_cohort_pca.npz` | Scores、subject IDs、ages、selected coordinates、PCA weights 與 preprocessing parameters |
| `pca_scores.csv` | 每位 subject 的 PC1–PC3 scores |
| `predictions.csv` | Subject ID、split、actual age、predicted age、signed error 與 baseline |
| `metrics.json` | Experiment settings、package versions 與完整 metrics |
| `evaluation_by_age_group.csv` | 各 age group 的 evaluation metrics |
| `exploratory_svr.jpg` | Predicted vs. actual age，以及 error vs. age |
| `svr_from_pc_scores.joblib` | 從三個 PC scores 做 prediction 的 fitted scaler/SVR；不包含 raw-MRI preprocessing |

Outputs 包含 subject-level information，維持原專案規則不納入 Git。
後續正式 validation 須在每個 training fold 內重做整條 selection/PCA pipeline。
