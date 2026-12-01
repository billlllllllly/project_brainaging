# 顯著性分數的 3D 色階

## 圖例：Label 4 胼胝體體部

![Label 4 全部可檢定 voxel 與僅保留 q 小於 0.05 的 3D 比較](figures/label4_significance_3d.png)

左圖包含 **1,727** 個可檢定 voxel，右圖保留 **919** 個 q<0.05 的位置（約 53.2%）。三軸是 RAS 世界座標 mm；每點為原始 voxel 中心。紫色代表低 `−log10(q)`，黃色代表高分，兩圖及其他標籤共用色階。

右圖顯示通過門檻的位置分布，不代表這些位置皆隨年齡增加。色條上限來自跨區共同尺度，並非 Label 4 的最大值。請搭配[年齡斜率與相關係數](voxel_age_association.md)判斷方向；相鄰顯著點本身也不構成已通過空間 cluster 檢定的證據。

[回到圖文導覽](README.md)。

`src/voxel_significance_3d.py` 讀取原始 MRI、年齡及圖譜，在記憶體計算四組 Welch ANOVA 和 BH 校正。
將原始 voxel 中心的 `S = -log10(q)` 映射到 Viridis 色階。
`--labels` 只選擇出圖區域，預設檢定範圍及共同色階仍涵蓋全部 50 個標籤。

```powershell
python src/voxel_significance_3d.py
python src/voxel_significance_3d.py --labels 3 4 5 --output-dir outputs/callosal_significance_3d
```

預設輸出 `outputs/voxel_significance_3d/`：

- `plots/label_KK_significance_3d.jpg`：每區一張 JPEG，並列全部可檢定點與 q<0.05 點。

紫色低分、藍綠中間、黃色高分；灰色叉號表示無法檢定，不將 NaN 畫成 0。
有分數的點保持同一套色階與不透明度，避免透明度被誤讀為分數差異。
紅色刻線表示 `S ≈ 1.301`（q=0.05）；顯著篩選使用原始 `q < 0.05`。
單純色階不強調門檻，需配合刻線或顯著點篩選判讀。

xyz 是 RAS 世界座標 mm，繪圖保持各軸實際長度比例。
圖中各點為 voxel 中心，分數來自全圖譜校正。
S 表示四組均值差異的統計證據，不是效應大小、年齡方向或差異發生的組別，
此圖也未額外檢定空間聚集或校正共變項。
