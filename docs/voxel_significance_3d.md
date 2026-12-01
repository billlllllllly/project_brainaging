# 顯著性分數的 3D 色階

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
