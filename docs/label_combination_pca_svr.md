# 前 2～11 名區域組合：各區 PCA 50% 與整合 SVR

共完成 10 組累加組合。Evaluation MAE 最低為前 10 名組合：**4.5769 年**，RMSE=5.7882 年，R²=0.5577。

相較單區域 Label 4 的 MAE=5.5274 年，降低 0.9505 年（17.20%）。此比較屬同一 evaluation split 上的探索結果。

![組合比較](figures/label_combination_pca_svr/combination_comparison.jpg)

## 組合結果

依原單區域 evaluation MAE 排名依序加入，每列為一個獨立訓練的 SVR；MAE/RMSE 單位為年。

| 區域數 | Labels | 總 PCs | Training MAE | Evaluation MAE | RMSE | R² | MAE 降低（相對 Label 4） |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [2](figures/label_combination_pca_svr/top_02_svr.jpg) | 4+39 | 33 | 2.5132 | 5.3135 | 6.6824 | 0.4105 | 0.2139 |
| [3](figures/label_combination_pca_svr/top_03_svr.jpg) | 4+39+5 | 51 | 2.1763 | 5.0029 | 6.3501 | 0.4677 | 0.5245 |
| [4](figures/label_combination_pca_svr/top_04_svr.jpg) | 4+39+5+36 | 67 | 2.0144 | 4.9461 | 6.2331 | 0.4871 | 0.5813 |
| [5](figures/label_combination_pca_svr/top_05_svr.jpg) | 4+39+5+36+3 | 88 | 1.8542 | 4.8383 | 6.0328 | 0.5196 | 0.6891 |
| [6](figures/label_combination_pca_svr/top_06_svr.jpg) | 4+39+5+36+3+19 | 92 | 1.8437 | 4.7177 | 5.9619 | 0.5308 | 0.8097 |
| [7](figures/label_combination_pca_svr/top_07_svr.jpg) | 4+39+5+36+3+19+6 | 96 | 1.8307 | 4.6381 | 5.8968 | 0.5410 | 0.8893 |
| [8](figures/label_combination_pca_svr/top_08_svr.jpg) | 4+39+5+36+3+19+6+27 | 110 | 1.7706 | 4.6528 | 5.8214 | 0.5526 | 0.8746 |
| [9](figures/label_combination_pca_svr/top_09_svr.jpg) | 4+39+5+36+3+19+6+27+29 | 120 | 1.7135 | 4.6000 | 5.7977 | 0.5563 | 0.9274 |
| [10](figures/label_combination_pca_svr/top_10_svr.jpg) | 4+39+5+36+3+19+6+27+29+50 | 124 | 1.6998 | 4.5769 | 5.7882 | 0.5577 | 0.9505 |
| [11](figures/label_combination_pca_svr/top_11_svr.jpg) | 4+39+5+36+3+19+6+27+29+50+21 | 134 | 1.6877 | 4.6768 | 5.8845 | 0.5429 | 0.8507 |

## 各區域 PCA 與模型設定

各區域沿用[原單區域實驗](label_pca_svr.md)已保存的 training-only PCA；每區保留累計解釋變異首次 ≥50% 的最少 PC 數，再按下列順序串接 scores。不是取 PC 數的一半，也不把各區 voxel 合起來重新 PCA。

| 排名 | Label | 區域 | PCs | 累計解釋變異 |
| ---: | ---: | --- | ---: | ---: |
| 1 | 4 | 胼胝體體部 | 24 | 50.35% |
| 2 | 39 | 右穹窿腳／終紋 | 9 | 51.07% |
| 3 | 5 | 胼胝體壓部 | 18 | 50.44% |
| 4 | 36 | 左扣帶（扣帶迴部） | 16 | 50.74% |
| 5 | 3 | 胼胝體膝部 | 21 | 50.77% |
| 6 | 19 | 右內囊後肢 | 4 | 51.14% |
| 7 | 6 | 穹窿柱與體 | 4 | 50.39% |
| 8 | 27 | 右後放射冠 | 14 | 50.59% |
| 9 | 29 | 右後丘腦輻射（含視輻射） | 10 | 50.61% |
| 10 | 50 | 左胼胝體毯部 | 4 | 53.57% |
| 11 | 21 | 右內囊豆狀核後部 | 10 | 51.03% |

- 相同 1064 人、851 training／213 evaluation，保留原 split 及 training row order。
- 各區補值、可用 voxel 判定、sample-SD 標準化及 exact SVD PCA 均由 training 估計；evaluation 僅套用固定參數。沒有新增 voxel 篩選。
- 串接後每個 PC 再以 training-only StandardScaler 標準化；RBF SVR、C=10、epsilon=1 年、gamma="scale"；無調參、第二次 PCA、target scaling、區域權重或 bias correction。
- 各區沒有額外等權處理；PC 較多的區域提供較多個標準化特徵。gamma 隨總 PC 數改變，實際值保存在 CSV/JSON。
- Training median baseline=61 歲，evaluation MAE=6.9343 年。
- 各組預測與 residual 圖使用相同座標範圍。紅色 OLS 線僅供描述，未用於校正。各年齡組指標及樣本數見 `evaluation_by_age_group.csv`。

## 解讀限制

區域加入順序來自同一 evaluation split 的單區域 MAE，且最佳組合也由這 10 組的 evaluation 結果選出。因此，即使 PCA、標準化及 SVR 都只用 training 擬合，這些誤差仍可能偏樂觀，不能視為獨立泛化驗證。若要確認最佳組合，需要另外未參與選區／選組合的資料，或將選區與組合選擇放進 nested cross-validation。

## 重現與驗證

從專案根目錄執行；需先存在 `outputs/label_pca_svr/` 的原單區域輸出。

```powershell
python src/label_combination_pca_svr.py
python src/label_combination_pca_svr.py --verify-only
python src/label_combination_pca_svr.py --plot-only
```

完整輸出：`outputs/label_combination_pca_svr/`。包含 `metrics.json`、`combination_metrics.csv`、`predictions.csv`、`evaluation_by_age_group.csv`、`split.csv`、`verification.json` 與每組 `features.npz`／`svr.joblib`。原區域 PCA 參數仍位於來源的 `label_XX/pca.npz`；JSON 保存來源路徑及 SHA256 以追溯，預測新資料需先套用來源各區 PCA，再按 labels／pc_offsets 串接並套用該組模型。

驗證涵蓋 11 區 PCA 的最少 50% 門檻、受試者與 split 順序、來源 SHA256、10 組特徵串接與 PC offsets、training-only PC scaler、SVR 參數與 gamma、saved model predictions、獨立算術重算 MAE/RMSE/R²/mean error、年齡組指標及圖片副本。Subject-level outputs 沿用專案規則不納入 Git。
