# Voxel 深度與四年齡組平均差異

## 圖例：Label 4 胼胝體體部

![Label 4 深度與 Welch 顯著性，以及相同配色的 3D 空間分區](figures/label4_depth_significance.png)

**左圖每點是一個原始 voxel**：橫軸是到標籤重建表面的最短距離（mm），縱軸是四組 Welch 檢定的 `−log10(q)`。虛線約 1.301 對應 q=0.05；深色黑框點通過門檻。八種顏色表示 B1～B8 空間區塊，右圖用相同顏色指出位置。

Label 4 的 1,727 個位置皆可檢定；這批 q 由全白質 21,113 個有效檢定共同校正。圖中相近深度也有不同分數，不能只憑深度判斷是否有年齡差異。高分不代表 consistency 較高，也不指出哪一組較高。深度與分數的關聯尚未另作正式檢定。

[回到圖文導覽](README.md) · [查看相同標籤的 3D 顯著性](voxel_significance_3d.md)。

`src/voxel_depth_age_significance.py` 預設產生 50 張 JHU 白質標籤散點圖。
一點是一個**原始標準空間 voxel**；相同 voxel 的每位受試者是一個獨立觀測單位。

## 數值定義

- x：原始 voxel 中心到該標籤重建表面的最短距離（mm）。
- y：`S = -log10(q)`，q 為四組 Welch ANOVA 的 p 值，經全體受檢 voxel 的 BH-FDR 校正。
- 顏色：各標籤 2×2×2 空間區塊（B1～B8）；深色黑框：q<0.05；淡色：q≥0.05；虛線：S=−log10(0.05)≈1.30103。
- 所有區域圖共用 x、y 範圍。深度並不是耦合值，橫軸顯示實際深度範圍。

年齡分為 50≤age<60、60≤age<70、70≤age<80、age≥80。輸入為逐人 MRI 值，
不是只有四個平均值。數值 0、NaN、Inf 各 voxel 分開排除；大於 2 的數值仍保留。
計算各組的有效 n、平均與樣本 SD（ddof=1）。

Welch ANOVA 比較四組母體平均是否相同，允許組別人數與變異數不同。
每組至少需要兩筆有效值與正的樣本變異數。全部組內值皆為相同常數時輸出 F=0,p=1；
其他含零變異數、缺組或數值失敗的情況輸出 NaN，並在 `test_status` 標示，
不會把無法檢定的 voxel 畫成「沒有差異」。

先完成全部 voxel 的 p 值，再對所有有限 p 共同執行一次 BH-FDR；**不分區域校正**。
數值 q 保留原值；只有轉成 log 分數時，使用 float64 tiny 作數值下限以避免無限值，
以 float64 進行運算。

## 深度與原始資料

沿用 `voxel_depth.py`：signed EDT → 既有 Catmull–Rom Tricubic → 零等值面 →
三角形表面距離。所有其他標籤包含 0 都是區域外，影像外仍為未知，不補表面。
預設 factor=4，2 mm 的 atlas 得到 0.5 mm 表面取樣；只有幾何被加密，受試者的
耦合值與樣本數不內插。原 atlas 仍限制解剖解析度。

## 執行與輸出

```powershell
python src/voxel_depth_age_significance.py
```

預設將各區 JPEG 存入 `outputs/voxel_depth_age_significance/plots/`。

如加入 `--labels 3 4 5`，只會在指定標籤的受檢 voxel 之間校正；檢定家族已改變，
不能直接和全白質 q 混用。預設全 50 標籤的分析較適合本次跨區域總覽。

## 解讀限制

高分表示四組平均不同的證據較強，不表示差異一定大，也不表示老年組較高。
若需要判斷方向或哪兩組不同，應回查四組平均，並另外規劃趨勢／事後比較。
目前未校正性別、頭動、站點等共變項；Welch 允許異變異，仍須考慮極端偏態與離群值。

BH 的 FDR 控制假設獨立或適當的正相依；MRI 有空間相依，正式推論可另採 BY 或
符合研究設計的置換方法。散點圖本身不檢定深度與分數的關聯，也不應把大量
相鄰 voxel 當成獨立受試者來檢定該關聯。

方法參考：[Welch ANOVA](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f_oneway.html)、
[FDR 校正](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.false_discovery_control.html)。

## 2×2×2 空間分區

`voxel_spatial_blocks.py` 在**每個標籤自己的 RAS 世界座標（mm）**中，
取 voxel 中心的各軸 min/max，中點 `(min+max)/2` 為切面。座標等於切面時
歸高半部；零跨度軸統一歸低半部，避免單點區域任意被放到 B8。
編號 `B = 1 + x_high + 2*y_high + 4*z_high`，共有八種固定配色。
x 增加往右、y 往前、z 往上；不使用有翻轉的原始儲存索引分區。
這是相對範圍的長方體，不保證正方體、等 voxel 數或纖維頭中尾，
不同標籤的 B 編號也不代表相同解剖位置。

每張 JPEG 並列深度散點圖與 3D 位置圖，兩張子圖的配色一致。3D 圖用叉號標示無法檢定的 voxel。
