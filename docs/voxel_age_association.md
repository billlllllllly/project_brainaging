# 逐 voxel consistency 與實際年齡的關聯

## 先看結果：Label 4 胼胝體體部

![Label 4 每十歲斜率、Pearson r 與 Spearman rho 的 voxel 分布](figures/label4_age_associations.png)

三張圖的橫軸依序是每十歲回歸斜率、Pearson r、Spearman ρ；縱軸都是 **voxel 數**，不是受試者人數。灰色外框為全部可估計位置，紅色為顯著正向，藍色為顯著負向。斜率與 Pearson 圖沿用 HC3 回歸 q，Spearman 使用自己的校正 q。Label 4 同時有正、負向位置，因此區域平均不能代表每個位置的變化。

## 全白質總覽

![全 50 個 JHU 標籤的顯著正負向 voxel 比例](figures/age_association_overview.png)

每列是一個區域；橫軸分母是該方法在該區的可檢定 voxel 數。紅、藍分別為顯著正、負向比例，灰色為未顯著。左右兩個方法各自做全白質 BH 校正，不能把顯著名單合併後仍宣稱同一 FDR 保證。這張圖適合比較方向與範圍，不表示效應大小。

[回到圖文導覽](README.md)。下文說明模型與校正方式。

```powershell
python src/voxel_age_association.py
```

預設全部 JHU 1～50，另存 `outputs/voxel_age_association/`。使用既有
`MRIDATA.mri_array` 的原始值與每位受試者的實際年齡，沒有用四組平均擬合，
沒有為不同年齡組重新加權。核對年齡 ID、重複受試者、原始 atlas 成員、
shape／affine。

## 每個 voxel 的主模型

`consistency_i = intercept_age65 + slope_decade * (age_i-65)/10 + error_i`

每位受試者一個觀測。排除 consistency 精確為0或非有限值及非有限年齡；
保留 >2，不裁切、不平滑、不內插。`slope_decade` 為每相差十歲的預測數值差，
`slope_year = slope_decade/10`。截距是65歲的預測值。
這是橫斷面受試者間關聯，不代表同一人十年的老化速度或年齡的因果效應。

OLS 斜率按中心化 x/y 計算。HC3 斜率變異數為
`sum((dx/Sxx * residual/(1-h))**2)`，`h = 1/n + dx**2/Sxx`。
以 `t = slope_decade/HC3_SE` 與自由度 `n-2` 作雙側檢定；95% CI 使用同一 t 臨界值，
屬逐 voxel 區間，不是多重比較校正過的同時區間。HC3 允許異質變異，
不會讓 OLS 斜率對離群值不敏感。

Pearson `r` 描述線性關係；含截距的單一自變數模型中 `R²=r²`。
Pearson 圖的顯著點沿用**HC3 回歸的 q**，沒有把另一個 Pearson 檢定當作獨立證據。

## Spearman 補充

先依每個 voxel 的有效配對受試者，分別對年齡與 consistency 取平均同分排名。
缺值模式不同時，年齡也必須重新排名。排名的 Pearson 相關即為 `spearman_rho`。
使用 SciPy Spearman 的大樣本 t 近似，`t=rho*sqrt((n-2)/(1-rho²))`。
保留 `spearman_small_n` 提醒新資料 n≤500 時宜改用置換檢定；本批有資料的
voxel 全部超過500位有效受試者。Spearman 描述單調關係，不保證任意非線性都能偵測。

## 校正與分類

回歸的全部有限 p 合為一個 BH-FDR 家族；Spearman 另成一個全標籤家族。
各以 q<0.05 判定顯著。兩家族各自控制，不能把兩者顯著名單聯集宣稱仍有同一
FDR 保證。也不沿用先前四組 Welch ANOVA 的 q。BH 依賴獨立或適當正相依條件，
空間相鄰 voxel 不當成獨立受試者。

每區、每方法均記錄：可檢定數、顯著正向、顯著負向、未顯著、無法檢定，
以及正負與總顯著比例。比例分母是**該方法可檢定 voxel 數**。非顯著不是已證實無關。

不足3個觀測、年齡或 consistency 為常數時不檢定，保留 NaN／原因。
HC3 另外排除槓桿值接近1，或殘差平方和小於 `64*eps*Syy` 的數值退化情況；
可能仍有可估計斜率或相關係數，但不強行指定回歸 p。Spearman 的資格獨立判定。

## 輸出與驗證

- `overview.jpg`：兩種方法的全標籤正負顯著比例。
- `plots/label_KK_associations.jpg`：每區斜率、Pearson r、Spearman ρ 的數量分佈。

每個區域取三個有效 voxel，以矩陣逆與 sandwich covariance 獨立核對 HC3，
並和 SciPy `linregress`、`spearmanr` 核對估計值；兩個 BH 家族各以排序公式核對。
原始 MRI 與既有四組分析檔不改寫。`--labels` 子集會縮小本次檢定家族，
不能與預設全白質結果混用。

已配準與調整共變項是不同步驟。本次只以年齡為解釋變項，未調整性別、頭動或站點。

方法：[OLS／Pearson](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.linregress.html)、
[HC3](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.HC3_se.html)、
[Spearman](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)。
