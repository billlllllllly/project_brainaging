# 各 label：訓練集 PCA 50% 與年齡 SVR

本次依更正設定：JHU labels 1–50 各自使用全部 voxel，各自建立 PCA 與 SVR。

同一批 1064 位受試者，沿用既有 851 training / 213 evaluation 分組與原 training row order。

- 每個 label 的補值平均、可用 voxel 判定、補值後 sample-SD 標準化與 exact SVD PCA **只由 training subjects 估計**。evaluation 只套用固定轉換。
- 全部 atlas voxel 均納入候選，不做年齡顯著性或 top-20% 篩選；exact zero/nonfinite 為缺失，值 >2 保留。training 中少於 2 筆有效值、全缺失或常數的欄位排除，不因 evaluation 值變動而恢復。
- 各 label 取 training 累計解釋變異首次 ≥50% 的最少 PC 數；不是固定 50 個 PC，也不是解釋 50% 年齡變異。
- PC scores 再用 training-only StandardScaler；RBF SVR、C=10、epsilon=1 year、gamma="scale"。無調參、target scaling、sample weighting、共變項調整或 bias correction。各區 PC 數與實際 gamma 不同。
- Baseline 為 training median age=61；evaluation MAE=6.9343 years。

本次前處理沒有使用 evaluation 資料估計參數，但相同 evaluation split 已在先前實驗多次查看，50% 門檻亦源於先前探索；區域排名屬探索結果，並非新的獨立確認。先前全腦模型採 age-informed top-20% selection 與 full-cohort PCA，不能把差異單獨歸因於區域或 PCA。

![各區域 MAE 比較](figures/label_pca_svr/label_comparison.jpg)

依 evaluation MAE 排序；MAE/RMSE 單位為年，R² 可以為負值。

| Label | 區域 | Atlas / usable voxels | PCs | 累計變異 | Training MAE | Evaluation MAE | RMSE | R² |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | [胼胝體體部](figures/label_pca_svr/label_04_svr.jpg) | 1727 / 1727 | 24 | 50.35% | 2.9954 | 5.5274 | 6.9880 | 0.3554 |
| 39 | [右穹窿腳／終紋](figures/label_pca_svr/label_39_svr.jpg) | 137 / 137 | 9 | 51.07% | 4.3299 | 5.6962 | 7.2046 | 0.3148 |
| 5 | [胼胝體壓部](figures/label_pca_svr/label_05_svr.jpg) | 1543 / 1543 | 18 | 50.44% | 3.3297 | 5.7094 | 7.1944 | 0.3167 |
| 36 | [左扣帶（扣帶迴部）](figures/label_pca_svr/label_36_svr.jpg) | 337 / 337 | 16 | 50.74% | 4.1208 | 6.0294 | 7.7146 | 0.2143 |
| 3 | [胼胝體膝部](figures/label_pca_svr/label_03_svr.jpg) | 1131 / 1131 | 21 | 50.77% | 3.3595 | 6.0460 | 7.6327 | 0.2309 |
| 19 | [右內囊後肢](figures/label_pca_svr/label_19_svr.jpg) | 501 / 501 | 4 | 51.14% | 5.7013 | 6.0643 | 7.8365 | 0.1893 |
| 6 | [穹窿柱與體](figures/label_pca_svr/label_06_svr.jpg) | 81 / 81 | 4 | 50.39% | 5.5415 | 6.1115 | 7.6399 | 0.2295 |
| 27 | [右後放射冠](figures/label_pca_svr/label_27_svr.jpg) | 452 / 452 | 14 | 50.59% | 3.8056 | 6.1520 | 7.5959 | 0.2383 |
| 29 | [右後丘腦輻射（含視輻射）](figures/label_pca_svr/label_29_svr.jpg) | 487 / 487 | 10 | 50.61% | 4.5286 | 6.2487 | 7.9706 | 0.1613 |
| 50 | [左胼胝體毯部](figures/label_pca_svr/label_50_svr.jpg) | 71 / 68 | 4 | 53.57% | 5.6677 | 6.3322 | 8.0496 | 0.1446 |
| 21 | [右內囊豆狀核後部](figures/label_pca_svr/label_21_svr.jpg) | 316 / 316 | 10 | 51.03% | 4.5484 | 6.3521 | 8.0863 | 0.1368 |
| 26 | [左上放射冠](figures/label_pca_svr/label_26_svr.jpg) | 924 / 924 | 16 | 51.09% | 3.9931 | 6.3570 | 8.0688 | 0.1406 |
| 30 | [左後丘腦輻射（含視輻射）](figures/label_pca_svr/label_30_svr.jpg) | 478 / 478 | 9 | 50.03% | 4.9655 | 6.3669 | 8.1446 | 0.1243 |
| 23 | [右前放射冠](figures/label_pca_svr/label_23_svr.jpg) | 856 / 856 | 17 | 50.58% | 3.7906 | 6.4015 | 8.0481 | 0.1449 |
| 25 | [右上放射冠](figures/label_pca_svr/label_25_svr.jpg) | 920 / 920 | 18 | 50.10% | 3.7376 | 6.4183 | 8.2463 | 0.1023 |
| 41 | [右上縱束](figures/label_pca_svr/label_41_svr.jpg) | 825 / 825 | 16 | 50.21% | 4.0295 | 6.5281 | 8.2717 | 0.0968 |
| 17 | [右內囊前肢](figures/label_pca_svr/label_17_svr.jpg) | 407 / 407 | 9 | 51.42% | 4.7358 | 6.5286 | 8.1620 | 0.1206 |
| 24 | [左前放射冠](figures/label_pca_svr/label_24_svr.jpg) | 865 / 865 | 21 | 51.02% | 3.7676 | 6.5359 | 8.2790 | 0.0952 |
| 34 | [左外囊](figures/label_pca_svr/label_34_svr.jpg) | 450 / 450 | 11 | 50.85% | 4.7007 | 6.6021 | 8.3343 | 0.0831 |
| 33 | [右外囊](figures/label_pca_svr/label_33_svr.jpg) | 466 / 466 | 13 | 50.74% | 3.9938 | 6.6121 | 8.3373 | 0.0824 |
| 1 | [中小腦腳](figures/label_pca_svr/label_01_svr.jpg) | 1898 / 1898 | 38 | 50.18% | 3.2565 | 6.6754 | 8.5247 | 0.0407 |
| 42 | [左上縱束](figures/label_pca_svr/label_42_svr.jpg) | 815 / 815 | 17 | 50.01% | 3.7666 | 6.6876 | 8.2646 | 0.0983 |
| 44 | [左上額枕束](figures/label_pca_svr/label_44_svr.jpg) | 55 / 55 | 3 | 50.90% | 6.3417 | 6.7758 | 8.5723 | 0.0299 |
| 46 | [左下額枕束](figures/label_pca_svr/label_46_svr.jpg) | 242 / 242 | 7 | 52.30% | 5.5993 | 6.8258 | 8.5903 | 0.0259 |
| 43 | [右上額枕束](figures/label_pca_svr/label_43_svr.jpg) | 59 / 59 | 3 | 51.03% | 6.5412 | 6.8282 | 8.7901 | -0.0200 |
| 18 | [左內囊前肢](figures/label_pca_svr/label_18_svr.jpg) | 392 / 392 | 8 | 52.34% | 5.3502 | 6.8603 | 8.6659 | 0.0086 |
| 9 | [右內側丘系](figures/label_pca_svr/label_09_svr.jpg) | 86 / 86 | 3 | 52.80% | 6.6182 | 6.8612 | 8.8794 | -0.0408 |
| 14 | [左上小腦腳](figures/label_pca_svr/label_14_svr.jpg) | 121 / 121 | 5 | 50.74% | 6.1407 | 6.8957 | 8.8557 | -0.0353 |
| 10 | [左內側丘系](figures/label_pca_svr/label_10_svr.jpg) | 83 / 83 | 2 | 53.42% | 6.8383 | 6.9006 | 8.9225 | -0.0509 |
| 35 | [右扣帶（扣帶迴部）](figures/label_pca_svr/label_35_svr.jpg) | 294 / 294 | 12 | 51.72% | 4.6431 | 6.9018 | 8.6665 | 0.0085 |
| 11 | [右下小腦腳](figures/label_pca_svr/label_11_svr.jpg) | 113 / 113 | 8 | 52.38% | 5.1689 | 6.9273 | 8.7395 | -0.0083 |
| 40 | [左穹窿腳／終紋](figures/label_pca_svr/label_40_svr.jpg) | 147 / 147 | 6 | 51.68% | 5.8090 | 6.9470 | 8.7689 | -0.0151 |
| 48 | [左鉤束](figures/label_pca_svr/label_48_svr.jpg) | 49 / 49 | 3 | 56.98% | 6.3834 | 6.9781 | 8.9111 | -0.0483 |
| 13 | [右上小腦腳](figures/label_pca_svr/label_13_svr.jpg) | 123 / 122 | 5 | 50.58% | 5.9939 | 6.9865 | 8.9342 | -0.0537 |
| 12 | [左下小腦腳](figures/label_pca_svr/label_12_svr.jpg) | 119 / 119 | 5 | 50.29% | 6.1131 | 6.9876 | 8.8315 | -0.0296 |
| 7 | [右皮質脊髓徑](figures/label_pca_svr/label_07_svr.jpg) | 176 / 176 | 7 | 51.18% | 5.5774 | 6.9994 | 8.8706 | -0.0387 |
| 37 | [右扣帶（海馬部）](figures/label_pca_svr/label_37_svr.jpg) | 153 / 153 | 13 | 50.12% | 4.3763 | 7.0087 | 8.7714 | -0.0156 |
| 32 | [左矢狀層（下縱束／下額枕束）](figures/label_pca_svr/label_32_svr.jpg) | 288 / 288 | 8 | 51.84% | 5.4885 | 7.0091 | 8.9706 | -0.0623 |
| 28 | [左後放射冠](figures/label_pca_svr/label_28_svr.jpg) | 446 / 446 | 9 | 50.15% | 4.7668 | 7.0125 | 8.7873 | -0.0193 |
| 47 | [右鉤束](figures/label_pca_svr/label_47_svr.jpg) | 47 / 47 | 2 | 50.19% | 6.8009 | 7.0295 | 9.0079 | -0.0711 |
| 2 | [橋腦橫行纖維](figures/label_pca_svr/label_02_svr.jpg) | 183 / 183 | 7 | 51.65% | 5.5242 | 7.0322 | 8.9407 | -0.0552 |
| 38 | [左扣帶（海馬部）](figures/label_pca_svr/label_38_svr.jpg) | 131 / 131 | 12 | 51.40% | 4.9650 | 7.0338 | 9.0074 | -0.0710 |
| 31 | [右矢狀層（下縱束／下額枕束）](figures/label_pca_svr/label_31_svr.jpg) | 286 / 286 | 9 | 50.80% | 5.0907 | 7.0464 | 8.9269 | -0.0520 |
| 16 | [左大腦腳](figures/label_pca_svr/label_16_svr.jpg) | 263 / 263 | 7 | 50.55% | 5.6846 | 7.0475 | 8.8597 | -0.0362 |
| 8 | [左皮質脊髓徑](figures/label_pca_svr/label_08_svr.jpg) | 178 / 178 | 8 | 50.38% | 5.5498 | 7.0762 | 9.0472 | -0.0805 |
| 20 | [左內囊後肢](figures/label_pca_svr/label_20_svr.jpg) | 477 / 477 | 5 | 53.17% | 6.0385 | 7.1213 | 8.9747 | -0.0633 |
| 49 | [右胼胝體毯部](figures/label_pca_svr/label_49_svr.jpg) | 78 / 77 | 4 | 53.09% | 6.1721 | 7.1262 | 8.9119 | -0.0484 |
| 45 | [右下額枕束](figures/label_pca_svr/label_45_svr.jpg) | 263 / 263 | 8 | 52.27% | 5.2972 | 7.1526 | 9.0662 | -0.0851 |
| 15 | [右大腦腳](figures/label_pca_svr/label_15_svr.jpg) | 268 / 268 | 9 | 50.63% | 5.0539 | 7.1538 | 9.2305 | -0.1248 |
| 22 | [左內囊豆狀核後部](figures/label_pca_svr/label_22_svr.jpg) | 311 / 311 | 3 | 51.66% | 6.5362 | 7.3757 | 9.2562 | -0.1310 |

各 label 獨立圖以相同座標範圍呈現 evaluation prediction 與 residual。紅色 OLS 線僅描述預測，沒有用來校正模型。各年齡組結果保存在 `evaluation_by_age_group.csv`；80+ 評估樣本少，請一併查看人數。

重現方式：

```powershell
python src/label_pca_svr.py
# 僅重繪已保存結果
python src/label_pca_svr.py --plot-only
```

完整輸出：`outputs/label_pca_svr/`，包含 `metrics.json`、`region_metrics.csv`、`predictions.csv`、`evaluation_by_age_group.csv`、`split.csv`，以及各 label 的 `pca.npz`（含 scores、weights、voxel 座標、完整 variance spectrum 與 training 前處理參數）及 `svr.joblib`（PC scaler 與 SVR）。subject-level outputs 沿用專案規則不納入 Git。

驗證包括 training PCA 與 sklearn 的數值對照、evaluation 改動不影響 fitted preprocessing 的測試，以及實際資料的 subject/split 對照、最少 PC 門檻、saved model predictions、training PC scaling 與獨立 metrics 重算。
