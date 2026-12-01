# 全白質逐 voxel 常態性診斷

執行：

```powershell
python src/voxel_normality.py
# 變更模擬次數請另存，保留可比較的設定
python src/voxel_normality.py --simulations 20000 --output-dir outputs/voxel_normality_20k
```

預設輸出至 `outputs/voxel_normality/`。

## 資料與分析單位

沿用 `MRIDATA.mri_array`，讀取原始共同空間格點的 FCT–DT consistency。
每個 JHU 標籤1–50、每個 voxel、每個年齡組各算一份指標。
四組為 `[50,60)`、`[60,70)`、`[70,80)`、`[80,∞)`。
受試者是觀測單位；不把同一人的其他 voxel 當成此 voxel 的樣本。

排除 exact zero、NaN、±inf，不補值、不裁切、不平滑。小於0或大於2的有限非零值仍保留。
每個 cell 的有效 n 分別記錄。n<3或所有有效值完全相同時不作常態性檢定，標為
`insufficient_n` 或 `constant`，不能當作通過常態。缺值排除後的診斷是針對保留值，
不會檢驗缺值機制是否造成選擇偏差。

## Q–Q RMSE

各 voxel × 組別單獨以樣本平均與樣本標準差（ddof=1）計算 z。
固定機率 `u=(k−0.5)/100`，即0.5、1.5、…、99.5百分位，避開常態的無限端點。
實際分位數採 numpy `method='linear'`；理論分位數為 `scipy.stats.norm.ppf(u)`。

`QQ-RMSE = sqrt(mean((quantile(z,u) − norm.ppf(u))²))`。

越小表示這100個分位點越接近標準常態；不代表已證明母體常態。
這是平移、正尺度變換不變的分布形狀指標，不是年齡差異、p值或效應量。
標準化不會讓偏態變成常態。100個分位點並不增加有效樣本數，最極端尾端也不在此網格中。

## 樣本數匹配的常態模擬

對資料中每一種實際有效 n，預設模擬10,000次獨立 N(0,1) 樣本。
每次都重新估計樣本平均及SD，再作完全相同的分位數計算。
亂數使用 `default_rng(SeedSequence([base_seed,n]))`，預設 seed=20261110；
結果不依 n 被處理的先後順序改變。

保存 null RMSE 的2.5、50、95、97.5百分位、完整排序模擬值，以及逐分位點的2.5–97.5百分位。
`rmse_over_null95 = observed_rmse / null_rmse_95th_percentile`。
比值>1僅表示超出該n下的單側95%參考上界；它未作多重比較校正，不能叫全腦顯著。
`rmse_null_percentile` 為模擬RMSE中不大於觀察值的百分比，僅是經驗排名，
不是常態機率、p值、q值；有限模擬使排名與參考界線有Monte Carlo誤差。

Q–Q灰帶是逐點95%模擬參考帶，並非整條曲線的同時信賴帶，也不是實際資料的bootstrap帶。

## Shapiro–Wilk 與校正

使用原始有效數值（未補值）計算 `scipy.stats.shapiro` 的 W 和 p。
將全部50標籤×四組有效p一次合為單一家族，使用BH校正，保存`shapiro_q`。
這些常態性p/q與先前年齡差異的p/q完全不同，不能混用。
q<0.05表示反對常態的證據；q>=0.05不能證明常態。不同n檢定力不同，
不以p/q大小單獨排列偏離程度。BH的FDR解讀需要其適用的相依性條件；
相鄰voxel相關，不能宣稱任何相依結構下皆精確保證FDR。

## 視覺呈現

- `normality_overview.jpg` 顯示各區、各組拒絕常態的 voxel 比例。
- `figures/` 含每區的 RMSE 比值、W 和 −log10(q) 熱圖。

熱圖按原始座標排序。RMSE 比值與 q 分數採全白質共用色階，以上界百分位數限制色階。
W 的範圍為 0–1。灰色表示無法計算。

執行時核對原始資料的座標與 affine；
每個標籤每組另取一個voxel，用獨立一維計算核對RMSE和SciPy Shapiro。
測試包括缺值/常數邊界、分位數定義、尺度不變性、聯合BH、模擬重現性、
常態資料參考涵蓋率與偏態辨識。

本工作只診斷各組內的分布，不自動篩除voxel、變更先前ANOVA/PCA或對非正態資料
作非線性轉換。是否更換年齡差異方法，應結合偏離程度與目標（平均或整體分布）判斷。

參考：[NIST](https://www.itl.nist.gov/div898/handbook/eda/section3/normprpl.htm)、
[SciPy Shapiro](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.shapiro.html)。
