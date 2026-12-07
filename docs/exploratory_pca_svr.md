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

<!-- regional-svr-comparison -->
## B、C、D：Regional features comparison（2026-12-01）

### Experiment settings

沿用 A 的 **同一批 851 位 training / 213 位 evaluation subjects**，random seed 42、80/20 split、依 50–59 / 60–69 / 70–79 / 80+ 分層。程式逐一核對 subject IDs、ages 與原本 split；A predictions 直接讀取原檔，沒有重新 training。

| Experiment | SVR inputs | Feature count |
| --- | --- | ---: |
| A（原本） | PC1–PC3 | 3 |
| B | 50 個 JHU regional means | 50 |
| C | 50 個 regional means + 50 個 regional SDs | 100 |
| D | PC1–PC3 + 50 個 regional means + 50 個 regional SDs | 103 |

Regional features 使用 **完整 JHU labels 1–50 內的所有 atlas positions**，不是只使用 top-20% selected voxels。每位 subject、每個 region 分別計算：

- Mean：該 region 有效 consistency values 的 arithmetic mean。
- SD：同一組有效 values 的 population SD（ddof=0），描述 region 內 spatial variation。
- 精確 0、NaN、Inf 排除；大於 2 的 values 保留，不 clipping。沒有有效 voxels 時該 region 記為 missing；僅一個有效 voxel 時 SD=0。
- 不把 atlas voxel count、valid count、subject ID、age 或 age group 當成 input features。

B/C/D pipeline：**training-only mean imputation → training-only StandardScaler → RBF SVR**。固定 C=10、epsilon=1 year、gamma="scale"；沒有 hyperparameter search、PC block reweighting、sample weighting 或 age-bias correction。

`gamma="scale"` 是相同規則，但 standardization 後各 model 的實際 gamma 會隨 feature count 改變；因此這是固定 pipeline recipe 的比較，並未逐 model 最佳化。

| Experiment | Actual fitted gamma | Missing feature entries（all subjects） |
| --- | ---: | ---: |
| A | 0.33333333 | 0 |
| B | 0.02000000 | 0 |
| C | 0.01000000 | 0 |
| D | 0.00970874 | 0 |

### Overall results

Baseline 沿用 training median age = 61；evaluation MAE=6.9343 years、RMSE=8.8347 years、R²=-0.0304。

| Experiment | Training MAE | Evaluation MAE | Evaluation RMSE | Evaluation R² | MAE 減少量 vs. A |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 5.1412 | 5.4499 | 6.9967 | 0.3538 | +0.0000 |
| B | 2.6826 | 5.2275 | 6.6053 | 0.4240 | +0.2225 |
| C | 2.2115 | 5.2894 | 6.6312 | 0.4195 | +0.1605 |
| D | 2.1160 | 5.1344 | 6.4511 | 0.4506 | +0.3155 |

MAE、RMSE 與 MAE 減少量的單位為 years；減少量為正表示優於 A。

#### A：PC1–PC3

![A：PC1–PC3 的 SVR predictions 與 errors](figures/regional_svr_A.jpg)

#### B：Regional means

![B：50 regional means 的 SVR predictions 與 errors](figures/regional_svr_B.jpg)

#### C：Regional means + SDs

![C：Regional means 加 SDs 的 SVR predictions 與 errors](figures/regional_svr_C.jpg)

#### D：PC1–PC3 + regional means + SDs

![D：PC1–PC3 加 regional means 與 SDs 的 SVR predictions 與 errors](figures/regional_svr_D.jpg)

各張圖片的左圖為 predicted vs. chronological age，紅線是 evaluation OLS regression，黑色虛線為 y=x，灰色點線為 baseline。右圖為 signed error。四張圖片使用一致的 axis limits，OLS lines 僅供描述，沒有修正 predictions。

### Results by age group

| Age group | Evaluation n | A MAE | B MAE | C MAE | D MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50-59 | 94 | 4.5293 | 5.0180 | 5.2574 | 5.0500 |
| 60-69 | 68 | 4.6528 | 3.7432 | 3.6563 | 3.6613 |
| 70-79 | 42 | 7.4217 | 6.7708 | 6.4889 | 6.3044 |
| 80+ | 9 | 11.8866 | 11.4280 | 12.3650 | 11.6859 |

| Age group | A mean signed error | B mean signed error | C mean signed error | D mean signed error |
| --- | ---: | ---: | ---: | ---: |
| 50-59 | +4.1254 | +3.9394 | +4.2266 | +4.0247 |
| 60-69 | -1.6885 | -0.8857 | -0.4510 | -0.5451 |
| 70-79 | -6.9803 | -5.9427 | -5.8096 | -5.4631 |
| 80+ | -11.8866 | -11.4280 | -12.3650 | -11.6859 |

正 signed error 表示高估；負值表示低估。80+ evaluation 只有 9 人，不能將該組的差異視為穩定結論。

### Interpretation and limitations

本次固定設定中，**D 的 evaluation MAE 最低（5.1344 years）**。這是單次、已反覆查看的 evaluation split 的描述性比較，沒有 statistical significance 或 external validation 的主張。

- A → B：以 regional means 取代三個 PCs，evaluation MAE 降低 0.2225 years。
- B → C：加入 regional SDs，evaluation MAE 增加 0.0619 years。
- C → D：再加入 PC1–PC3，evaluation MAE 降低 0.1550 years。

B/C/D 的 training MAE 為 2.12–2.68 years，evaluation MAE 卻為 5.13–5.29 years，出現明顯的 training/evaluation gap，提示 overfitting 疑慮。加入更多 features 並未帶來同等幅度的 evaluation 改善。

相較 A，B/C/D 在 60–69 與 70–79 的 MAE 較低，但 50–59 的 MAE 反而較高；80+ 的 MAE 仍約 11–12 years。整體 MAE 的改善沒有消除高估較年輕 subjects、低估較年長 subjects 的傾向。

**B/C** 的 regional extraction 是 per-subject calculation，沒有使用 age selection 或 PCA；imputation 和 scaling 只 fit training data。**A/D** 仍使用 full-cohort age-informed voxel selection 與 PCA，因此繼承原本 leakage。B/C 的 training pipeline 雖沒有這項 leakage，但本次 evaluation set 已用於探索、比較 models，仍不是新的 independent confirmation。

加入 features 也改變 RBF distance geometry 和實際 gamma；performance 差異不能直接解釋為某 feature 的 biological effect。Training/evaluation gap、age imbalance 與固定未調參的設定也需要一併考慮。

### Reproduction and outputs

```powershell
python src/exploratory_regional_svr.py
```

必須先有 A 的 `outputs/exploratory_top20_pca_svr/`。新 outputs 存於 `outputs/exploratory_regional_svr/`：

- `metrics.json`：共同設定、per-model metrics、實際 gamma、missing counts、package versions。
- `regional_features.csv`：每位 subject 的 50 means、50 SDs 與 valid voxel counts（counts 僅供 QC）。
- `predictions.csv`：同一批 subjects 的 split、actual age 與 A/B/C/D predictions。
- `evaluation_by_age_group.csv`：各組 MAE、RMSE、R²、signed error。
- `model_B.joblib`、`model_C.joblib`、`model_D.joblib`：包含 imputer/scaler/SVR 的 fitted pipelines。
- `regional_svr_A.jpg`、`regional_svr_B.jpg`、`regional_svr_C.jpg`、`regional_svr_D.jpg`：四張獨立圖片；另複製到 `docs/figures/`。

僅更新圖片與本節 report、不重新 training：`python src/exploratory_regional_svr.py --plot-only`。

Outputs 含 subject-level information，沿用專案規則不納入 Git。

Verification：regional extraction 的 2 個 tests 通過，涵蓋 zero/nonfinite exclusions、保留 >2、population SD、empty regions 與 per-subject/per-region independence。另獨立核對 subject alignment、原始 split、feature counts、saved-model predictions、training-only imputation/scaling、MAE/RMSE/R² 與文件圖檔一致性。

<!-- pca-count-svr -->
## PC count comparison：10、50、150、300 PCs（2026-12-07）

### Experiment settings

本輪只改變 SVR 使用的 PC count，比較 **PC1–PC10、PC1–PC50、PC1–PC150、PC1–PC300**。不加入 B/C/D 的 regional means 或 SDs。原本 PC1–PC3 的 A 保留作 reference。

- 使用 A 保存的同一份 **4,223 個 top-20% voxel positions**，不更換 selection。原 selection 來自全體 subjects 的四組 Welch ANOVA 與 whole-atlas BH q ranking。
- 重新讀取同一批 1,064 subjects，使用原本 full-cohort mean imputation、sample-SD standardization、exact economy SVD 與 sign convention；一次計算 300 PCs，各組取同一 PCA 的前 k 個 scores。
- 核對 subject IDs、ages、selected coordinates/labels、preprocessing parameters、前三個 scores/weights 及完整 explained-variance spectrum 與 A 一致，避免不同 PCA basis 影響比較。
- 沿用 A **相同的 851 training / 213 evaluation subjects**，80/20 split、seed=42，依 50–59、60–69、70–79、80+ 分層；同時保留原 training row order。
- SVR inputs 再經 **training-only StandardScaler**；RBF kernel、C=10、epsilon=1 year、gamma="scale"。Age 保留 years，沒有 target scaling、hyperparameter tuning、sample weighting 或 bias correction。
- StandardScaler 讓各個 PC 的 training variance 為 1；因此後面原本 variance 較小的 PCs 也會被提升到相同尺度。這沿用 A 的 recipe，但不代表 variance 越高的 PCs 在 SVR 中權重越大。
- `gamma="scale"` 的實際值隨 PC count 改變；這是固定 pipeline recipe 的比較，不是固定 numerical gamma 或每組個別調參後的比較。
- Baseline：training median age=61；evaluation MAE=6.9343 years。

**Exploratory limitation：** 全體 subjects 已參與 voxel selection、imputation、voxel standardization 與 PCA，且 evaluation split 已多次查看。本輪仍不是 independent validation，不使用 evaluation OLS line 校正 predictions。

### Cumulative explained variance and prediction results

Cumulative explained variance 指 **selected、standardized voxel features 的 variance**，不是 age explained variance、prediction accuracy 或 SVR R²。

| SVR inputs | Cumulative feature variance | Training MAE | Evaluation MAE | Evaluation RMSE | Evaluation R² | Actual gamma |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PC1–PC3 | 19.10% | 5.1412 | 5.4499 | 6.9967 | 0.3538 | 0.33333333 |
| PC1–PC10 | 28.03% | 3.5140 | 5.0780 | 6.3555 | 0.4668 | 0.10000000 |
| PC1–PC50 | 45.75% | 1.9408 | 4.7132 | 5.9065 | 0.5395 | 0.02000000 |
| PC1–PC150 | 65.28% | 1.6131 | 5.0429 | 6.3188 | 0.4729 | 0.00666667 |
| PC1–PC300 | 79.88% | 1.6032 | 5.3058 | 6.7072 | 0.4061 | 0.00333333 |

MAE 與 RMSE 的單位為 years。PC1–PC3 直接使用原 A 的 predictions；沒有重新 training A。

### Results by age group

| Age group | Evaluation n | 3 PCs MAE | 10 PCs MAE | 50 PCs MAE | 150 PCs MAE | 300 PCs MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50-59 | 94 | 4.5293 | 4.8345 | 4.3935 | 5.0030 | 5.1373 |
| 60-69 | 68 | 4.6528 | 3.9372 | 3.3620 | 3.0068 | 2.7804 |
| 70-79 | 42 | 7.4217 | 6.7069 | 6.3384 | 6.8549 | 7.8035 |
| 80+ | 9 | 11.8866 | 8.6380 | 10.6756 | 12.3869 | 14.4906 |

| Age group | 3 PCs signed error | 10 PCs signed error | 50 PCs signed error | 150 PCs signed error | 300 PCs signed error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50-59 | +4.1254 | +4.4382 | +3.5318 | +4.1651 | +4.6957 |
| 60-69 | -1.6885 | -1.1762 | -0.5112 | -0.3488 | -0.6762 |
| 70-79 | -6.9803 | -5.6739 | -6.0901 | -6.8549 | -7.8035 |
| 80+ | -11.8866 | -8.6380 | -10.6756 | -12.3869 | -14.4906 |

Signed error = predicted − chronological age；正值為高估、負值為低估。80+ evaluation 僅 9 人。

### Independent figures

每組使用獨立圖片，左圖有 evaluation OLS line、y=x 與 median baseline；右圖是 signed error。四張圖使用相同 axis limits，OLS 僅描述 evaluation predictions。

#### PC1–PC10

![PC1–PC10 的 exploratory SVR predictions 與 errors](figures/pca_svr_pc10.jpg)

#### PC1–PC50

![PC1–PC50 的 exploratory SVR predictions 與 errors](figures/pca_svr_pc50.jpg)

#### PC1–PC150

![PC1–PC150 的 exploratory SVR predictions 與 errors](figures/pca_svr_pc150.jpg)

#### PC1–PC300

![PC1–PC300 的 exploratory SVR predictions 與 errors](figures/pca_svr_pc300.jpg)

### Interpretation

在這個固定設定與 split 下，包含 A reference 的五組中，**PC1–PC50 的 evaluation MAE 最低（4.7132 years）**。這是描述性結果，尚未做 statistical significance 檢定。

- 10 PCs 相較 3 PCs：evaluation MAE 降低 0.3720 years；training/evaluation MAE gap = 1.5640 years。
- 50 PCs 相較 3 PCs：evaluation MAE 降低 0.7368 years；training/evaluation MAE gap = 2.7724 years。
- 150 PCs 相較 3 PCs：evaluation MAE 降低 0.4070 years；training/evaluation MAE gap = 3.4298 years。
- 300 PCs 相較 3 PCs：evaluation MAE 降低 0.1441 years；training/evaluation MAE gap = 3.7026 years。

本次結果沒有隨 PC count 單調改善：50 PCs 的整體 evaluation MAE 最低，但 150/300 PCs 的 training MAE 約 1.61/1.60 years，evaluation MAE 卻回升至 5.04/5.31 years，呈現更大的 training/evaluation gap，提示 overfitting 疑慮。

50 PCs 也不是每個 age group 都最佳：80+ 的 MAE 在 10 PCs 為 8.6380 years、50 PCs 為 10.6756 years、300 PCs 為 14.4906 years。各組仍有高估較年輕 subjects、低估較年長 subjects 的傾向；80+ 僅 9 人，差異不宜過度解讀。

保留更多 feature variance 不保證保留更多可泛化的 age signal；後段 PCs 可能包含其他 individual variation 或 noise。PC scaling、RBF distance geometry 與實際 gamma 也隨設定影響結果，不能只由本輪差異判斷各 PCs 的 biological meaning 或最佳 PC count。

### Reproduction and outputs

```powershell
python src/exploratory_pca_count_svr.py
```

僅從 saved predictions 更新圖片與 report：`python src/exploratory_pca_count_svr.py --plot-only`。

新 outputs：`outputs/exploratory_pca_count_svr/`，保留原 A/B/C/D files。

- `pca_300.npz`：300 個 scores/weights、完整 explained variance、subject IDs、selection 與 preprocessing parameters。
- `pca_scores.csv`：每位 subject 的 PC1–PC300。
- `predictions.csv`：同一 split 的 3/10/50/150/300 PCs predictions。
- `metrics.json`、`evaluation_by_age_group.csv`：完整 metrics、設定、OLS coefficients 與 package versions。
- `svr_pc10.joblib`、`svr_pc50.joblib`、`svr_pc150.joblib`、`svr_pc300.joblib`：各組 score scaler/SVR。
- `pca_svr_pc10.jpg`、`pca_svr_pc50.jpg`、`pca_svr_pc150.jpg`、`pca_svr_pc300.jpg`：四張獨立結果圖，另保存於 `docs/figures/`。

Subject-level outputs 不納入 Git。既有 PCA 的 5 個 tests 通過。Verification 包含原 A 的 subject/split/PCA 對照、PCA weights orthogonality、scores variance、重建殘餘 variance 與完整 variance spectrum 的數值核對；另獨立核算各組 training/evaluation MAE、RMSE、R²，核對 saved-model predictions、training-only PC scaling、四張圖片與文件 links，以及更新 B/C/D report 時保留本節。
