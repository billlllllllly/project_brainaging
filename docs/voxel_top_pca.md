# 最顯著前20%白質 voxel 的 PCA

## 全白質結果：前 20% voxel

![1,064 人與 4,223 個入選 voxel 的前三個 PCA 分數投影](figures/pca_top20_scores.png)

每點是一位受試者，三張圖分別是 PC1–PC2、PC1–PC3、PC2–PC3。顏色是 50–59、60–69、70+；X 是組中心，不是信賴區間。PC1 方向上組中心有所移動，但個人資料仍大量重疊。這是全白質合做一個 PCA，不是 Label 4 單獨的 PCA。

![前 20% voxel PCA 的個別與累積解釋變異](figures/pca_top20_variance.png)

左圖顯示前 20 個成分各自的變異比例，右圖顯示完整累積比例。PC1、PC2、PC3 分別為 **13.21%、3.82%、2.07%**，合計 **19.10%**；散點圖只呈現其中一部分資訊。這不是年齡解釋比例或分類準確率。

## 對照：前 10% voxel

![前 10% 的 2,112 個 voxel 對 1,064 人重做 PCA 的分數](figures/pca_top10_scores.png)

![前 10% voxel PCA 的個別與累積解釋變異](figures/pca_top10_variance.png)

縮小到 **2,112** 個 voxel 後，前三個成分分別為 **18.29%、3.21%、2.77%**，合計 **24.27%**。兩版的特徵集合不同，較高比例不能直接代表較佳預測能力；兩版皆可看到群組重疊。

**兩版都先用同一批人的年齡差異選 voxel，再做 PCA，因此屬年齡知情的探索。** 若要驗證預測能力，必須在訓練資料內完成篩選、補值、標準化與 PCA，再套用到獨立測試資料。

[回到圖文導覽](README.md)。下文保留完整選取規則與公式。

程式：`src/voxel_top_pca.py`（選取／前處理／PCA）與
`src/voxel_top_pca_report.py`（JPEG 繪圖）。

```powershell
python src/voxel_top_pca.py
```

預設另存 `outputs/voxel_top20_pca/`，全白質只擬合**一個**PCA。

## 1. 選取規則

預設從原始影像計算四組（50–59、60–69、70–79、80+）Welch ANOVA 的全白質 BH 校正 q。
這裡的「最顯著」指 q 最小，不是斜率最大、相關最大或 consistency 最大。
先排除原本 p／q 無法計算的 voxel，再取 `ceil(0.20*N)`，目前
`N=21,113`，所以入選 `4,223` 個。q 相同時按原始 p，再按圖譜中的 voxel 索引排序，
維持固定數量。

這是全白質共同前20%，不保證每個JHU標籤都占20%；也沒有再加一次q<0.05條件。

若要改變排序問題，可執行下列命令並另存資料夾：

```powershell
# 年齡回歸 HC3 的校正 q
python src/voxel_top_pca.py --selection regression --output-dir outputs/voxel_top20_regression_pca

# 改以50–59、60–69、70+三組重做Welch，再全白質BH校正
python src/voxel_top_pca.py --selection welch3 --output-dir outputs/voxel_top20_threegroup_pca
```

各分析使用相同的原始 MRI、年齡和圖譜輸入。

## 2. PCA 的觀測與特徵

原始影像經既有 `MRIDATA.mri_array` 讀取，沿用已配準標準空間，並核對每個檔案的
shape／affine、受試者ID與年齡。對每位受試者，取4,223個入選位置的原始
FCT–DT consistency；不將數值平均成區域值，也不用四個／三個年齡組平均當觀測。

資料矩陣 `X`：**1,064位受試者 × 4,223個voxel**。每列是一個人，每欄是同一個位置。
PCA 沒有輸入年齡、組別、q、顯著性分數或深度。這些資料另作選取與標註。

著色組別：50≤age<60、60≤age<70、age≥70，包含原先80+。
這三組用於顏色與描述統計，並未替代預設四組Welch的篩選依據。
每個人權重相同；沒有因三組人數不同而額外平衡年齡組。

## 3. 缺值與標準化

沿用原約定：精確0、NaN、Inf視為無效觀測；大於2的值保留。
PCA 需要完整矩陣，因此每個voxel的缺值，以該位置全部有效受試者的平均補值。
不按年齡組分別補值，以免直接把組別差異填入資料。
保留每欄與每人的補值數；整欄無效、只有一筆有效值或數值為常數的欄位記錄後排除，
不從後面的排名補選其他voxel。

對每個voxel按補值後的全體平均與樣本標準差（ddof=1）計算：

`Z_ij = (X_filled_ij - mean_j) / sd_j`

各欄平均約0、樣本變異1。這讓分析聚焦各位置相對於自身平均的共同變化，
避免原始變異大的位置自動主導PC。不同於只中心化的PCA，這是相關結構尺度的PCA。
再扣除浮點殘餘欄平均後做SVD。沒有空間內插、平滑、離群值裁切或白化。

## 4. 精確 PCA

SciPy economy SVD：`Z = U diag(s) Vᵀ`。

- `Vᵀ`每一列是主成分的voxel權重方向。
- 受試者分數 `T = ZV = U diag(s)`，所以每位受試者得到PC1、PC2等座標。
- 各成分變異 `lambda_k = s_k²/(n-1)`。
- 解釋變異比例 `EVR_k = lambda_k / sum(lambda)`。

以完整 SVD 計算變異光譜。
每個PC把最大絕對權重的符號固定為正，同步翻轉分數；符號本身沒有老化方向含義。

## 5. 圖與輸出

- `pca_scores.jpg`：PC1–PC2、PC1–PC3、PC2–PC3；X為各組分數中心，不是信賴區間。
- `explained_variance.jpg` 顯示前 20 個成分及完整累積變異光譜。

PC百分比是入選且標準化voxel的變異比例，不是「年齡解釋多少」、
分類正確率或統計顯著性。PC1選最大變異方向，不保證年齡分離最大。

## 6. 解讀的必要限制

PCA 本身不使用年齡標籤，但**前一步選voxel已使用同一批人的年齡**，
所以完整流程是年齡知情的探索。群組分離不能當成獨立證據證明分類能力，
也不適合再對同一批PC分數作未校正的年齡顯著檢定來宣稱新發現。

若要預測驗證，先保留測試資料，在訓練資料中重做顯著性篩選、補值、標準化與PCA；
再把訓練參數套到測試資料。交叉驗證時也應逐fold重做整條流程。
目前未調整性別、頭動、站點等共變項，不把橫斷面群組差異視為老化因果。

單元測試核對分組、排名與同分處理、補值、常數欄排除、與scikit-learn完整PCA／Gram特徵值的對照。
實際運算核對原資料與先前各組統計，並核對 `Z@V=scores`、正交權重、分數變異及重建殘餘變異。

參考：[SciPy SVD](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.svd.html)、
[PCA定義](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)、
[特徵選擇與資料洩漏](https://scikit-learn.org/stable/common_pitfalls.html)。
