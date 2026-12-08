# 文件圖片來源

這個資料夾只保留圖文文件所用的既有結果快照，可正常納入 Git。完整運算輸出仍放在被忽略的 `outputs/`。相對路徑以下均以專案根目錄為起點。

| 文件圖片 | 原始結果 |
| --- | --- |
| `whole_brain_mean_sd.png` | `outputs/age_group_mean_std_histograms.png` |
| `whole_brain_boxplots.png` | `outputs/age_group_boxplots.png` |
| `label4_histogram.png` | `outputs/jhu_whole_atlas/02_corpus_callosum/jhu_labels_age_group_mean_histograms.png`，只裁取 Label 4 面板 |
| `label4_subject_means.png` | `outputs/audit_corpus_callosum/callosal_subject_means_vs_age.png`，只裁取 Label 4 面板 |
| `label4_depth_significance.png` | `outputs/voxel_depth_age_significance/plots/label_04_depth_significance.png` |
| `label4_significance_3d.png` | `outputs/voxel_significance_3d/plots/label_04_significance_3d.png` |
| `label4_age_associations.png` | `outputs/voxel_age_association/plots/label_04_associations.png` |
| `age_association_overview.png` | `outputs/voxel_age_association/overview.png` |
| `label4_normality.png` | `outputs/voxel_normality/figures/label_4_normality.png` |
| `normality_overview.png` | `outputs/voxel_normality/normality_overview.png` |
| `pca_top20_scores.png`、`pca_top20_variance.png` | `outputs/voxel_top20_pca/pca_scores.png`、`explained_variance.png` |
| `pca_top10_scores.png`、`pca_top10_variance.png` | `outputs/voxel_top10_pca/pca_scores.png`、`explained_variance.png` |
| `exploratory_svr.jpg` | `outputs/exploratory_top20_pca_svr/exploratory_svr.jpg`；full-cohort top-20% PCA（PC1–PC3）的 exploratory SVR |
| `regional_svr_A.jpg` | `outputs/exploratory_regional_svr/regional_svr_A.jpg`；A：PC1–PC3 |
| `regional_svr_B.jpg` | `outputs/exploratory_regional_svr/regional_svr_B.jpg`；B：50 regional means |
| `regional_svr_C.jpg` | `outputs/exploratory_regional_svr/regional_svr_C.jpg`；C：Regional means + SDs |
| `regional_svr_D.jpg` | `outputs/exploratory_regional_svr/regional_svr_D.jpg`；D：PC1–PC3 + regional means + SDs |
| `pca_svr_pc10.jpg` | `outputs/exploratory_pca_count_svr/pca_svr_pc10.jpg`；PC1–PC10 |
| `pca_svr_pc50.jpg` | `outputs/exploratory_pca_count_svr/pca_svr_pc50.jpg`；PC1–PC50 |
| `pca_svr_pc150.jpg` | `outputs/exploratory_pca_count_svr/pca_svr_pc150.jpg`；PC1–PC150 |
| `pca_svr_pc300.jpg` | `outputs/exploratory_pca_count_svr/pca_svr_pc300.jpg`；PC1–PC300 |

除了上述兩張裁取面板，其餘圖片均原樣複製，沒有更改數據、色階或繪圖內容。完整面板中的圖例由[分布說明頁](../distributions.md)文字補充。

更新時先用方法頁的指令重新產圖，再替換這裡對應的快照。現行程式通常輸出 JPEG；若改用 JPEG，請同步修改 Markdown 的副檔名，確認標籤、分組、校正範圍與文字敘述一致。不要只改圖片而保留舊數字，也不必把全部 `outputs/` 加入 Git。

[回到圖文導覽](../README.md)。

各 label 的 training-only PCA 50% 與獨立 SVR 圖片放在 `label_pca_svr/`：
`label_comparison.jpg` 與 `label_01_svr.jpg`–`label_50_svr.jpg`，原始圖由
`python src/label_pca_svr.py` 產生於 `outputs/label_pca_svr/` 並原樣複製。
設定與完整數值見[各 label 分析](../label_pca_svr.md)。

區域組合 PCA/SVR 圖保存在 `label_combination_pca_svr/`：
`combination_comparison.jpg` 與 `top_02_svr.jpg`–`top_11_svr.jpg`，由
`python src/label_combination_pca_svr.py` 產生於 `outputs/label_combination_pca_svr/` 並原樣複製。
設定與完整數值見[前 2～11 名區域組合分析](../label_combination_pca_svr.md)。
