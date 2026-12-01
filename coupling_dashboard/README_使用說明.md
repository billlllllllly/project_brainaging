# 白質耦合研究台

使用共同遮罩中的固定 voxel 地址，查看 1,064 位受試者的 coupling 與年齡關係。提供神經束摘要、逐 voxel 散點圖、三方向切片、統計表與 NIfTI 結果。此版本在本機執行，尚未部署或發布分享網址。

## 開啟介面

1. 電腦需有 Python 3（建議 3.11 或更新版本）。在本資料夾開啟終端機，第一次使用執行：

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. 雙擊 `啟動介面.cmd`，或執行：

   ```powershell
   python -X utf8 serve_dashboard.py --open
   ```

3. 瀏覽器會開啟終端機顯示的網址，預設為 `http://127.0.0.1:8765`；若埠已使用，會嘗試之後 9 個埠。
4. 使用期間保留終端機；按 `Ctrl+C` 停止。請透過本機網址開啟，勿直接雙擊 `web/index.html`。

已有 `results`，不需重新跑分析。頁面、圖表與資料由本機服務提供，不依賴外部 CDN，也不會上傳原始影像。安裝套件時需要取得相依套件。服務只監聽 `127.0.0.1`，其他電腦無法用此網址存取。

## 怎麼看

- **神經束分析：**搜尋或選取左側 JHU 神經束；切換每人的區域「中位數／平均值」。散點圖每個點代表一個人；可查看 Pearson r、每 10 歲斜率、信賴區間、p 與 FDR q。
- **單一 voxel 分析：**進入選定神經束，或選「全共同遮罩」。點選切片、表格，或輸入從 0 起算的 `i,j,k`，查看該固定位置的跨人數據。畫面另列毫米座標。
- **空間顏色：**可切換年齡斜率、Pearson r 或平均 coupling；「只上色 q < 0.05」只是顯示篩選，不重新計算統計。淡灰色是共同遮罩參考範圍，並非個人的 T1 解剖底圖。
- **下載：**圖表按鈕匯出 PNG；上方選單下載 CSV 與主要 NIfTI 圖。其餘結果可直接從 `results` 取用。

JHU 編號是區域名稱的代碼，不是 coupling。標籤 6 為 **Fornix 的柱與體**，不是單獨穹窿柱。全共同遮罩包含 JHU 未標記的位置；這些位置仍能逐 voxel 分析。

## 每人平均 coupling：50 個 label 的盒狀圖與累積人數比例

選取任一 JHU label，在四組年齡統計區即可看到兩張並列圖：

- **左圖：**橫軸是四個年齡組，縱軸是每位受試者在該 label 內的 voxel 平均 coupling。一人一點，滑鼠停在點上可查看編號、年齡與平均值。僅橫向錯開點位，縱向保留實際值。盒子是 Q1–Q3（線性插值分位數），黑線是這些個人平均值的中位數，鬚線是距 Q1/Q3 不超過 1.5 IQR 的最遠觀測值；鬚線之外的個人資料點仍完整保留。
- **右圖：**橫軸同樣是每人平均 coupling，縱軸為「組內平均 coupling ≤ x 的人數 ÷ 該組總人數」。每組使用自己的總人數當分母，階梯曲線涵蓋每個觀測值，累積至 100%。這是累積**人數**比例，與下方的累積 **voxel** 比例不同。

這兩張圖固定使用每人平均值，不受頂部「平均值／中位數」切換影響；該切換仍控制原本的年齡回歸與檢定表。50 個 label 各保留 1,064 個人資料點；四組為 [50,60)、[60,70)、[70,80)、80 歲以上，各 471、341、209、43 人。不同 label 的座標範圍依完整資料調整。

圖上可下載當前 label 的 SVG、PNG（3480×1650）與每人數值 CSV，也可下載全部圖檔 ZIP。`results/subject_mean_plots.zip` 包含 50 張 PNG（3600×1710）、50 張 SVG、50 份 CSV、分組摘要 `manifest.json` 與讀圖說明。網頁與批次圖使用同一組個人平均值與盒狀圖統計，版面略有不同。


## 四個年齡組：t-test、KS、ANOVA

神經束分析頁往下捲即可看到「同一 label · 四組年齡統計」。切換左側 JHU label 時，描述統計、voxel 累積分布（ECDF）、ANOVA 與兩兩比較會一起更新。上方平均值／中位數控制每人摘要值及其檢定；voxel ECDF 使用區域內全部 voxel，因此不受此按鈕影響。這裡的 label 指 **JHU 區域編號**，年齡 CSV 的 `label` 欄仍當作年齡。

「Voxel 累積分布（ECDF）與跨人離散程度」圖的縱軸為 **累積 voxel 數量比例**，不是上方新圖的累積人數比例。先對每位受試者 i、同一 label、每個 coupling 門檻 x 計算：

```text
F_i(x) = 該人該 label 中 coupling ≤ x 的 voxel 數 / 該人該 label 的 voxel 總數
組平均曲線 = 同年齡組所有人的 F_i(x) 平均
Variance(x) = 同年齡組所有人的 F_i(x) 樣本變異數（分母 n−1）
SD(x) = sqrt(Variance(x))
```

預設採用 **SD（標準差陰影）模式**，以平均 ECDF 曲線上下各 **1 個縱軸比例 SD** 顯示，亦可切換 ±2 或 ±3 SD。這是在每一個橫軸門檻分別計算的「比例 SD」，不是 coupling 數值的 SD；沒有除以 √n，因此不是標準誤或信賴帶。每位受試者權重相同；共同遮罩下，每人在同一 label 的 voxel 數相同。若組內不足兩人，不畫 SD 帶；沒有人的組別不畫曲線。

另可切換 **Variance（變異數）模式**：上方畫平均 ECDF，下方另畫每個 coupling 門檻的跨受試者樣本變異數。兩張圖的 coupling 範圍相同。Variance = SD²，單位為比例平方，因此不畫「平均比例 ± variance」；例如 SD=0.1 時，variance=0.01（比例平方）。下圖越高表示該門檻下的個體累積比例越分散。組內不足兩人時無法估計 variance，不畫該組 variance 曲線。

圖上陰影裁切於 0–100% 的合法比例範圍，後端保留未裁切的 SD 數值。使用完整資料最小／最大值、等距與分位數的共同門檻取樣曲線；每個取樣門檻的累積比例由全部 voxel 直接計數，曲線細節為取樣呈現。沒有刪除或截尾原始值。此圖使用既有 `coupling_matrix.npy` 中的 float32 coupling，按 label 延遲計算及快取；API `/api/tract` 的 `voxel_ecdf` 包含共同門檻、各組人數、平均比例、樣本 variance 與 SD。

Variance 與 SD 描述不同受試者的 voxel 分布差異，本身不會消除極值。既有 t-test、ANOVA、KS 仍針對每人的區域平均值／中位數；**下方 KS 並非對這張 voxel 平均 ECDF 重新檢定**，不應把同一人的多個 voxel 當作獨立受試者。更新後需要重新啟動 Python 服務，再重新整理網頁。

圖形採用論文式白底座標軸、藍／綠／橘／紅四組實線；SD 模式另加同色半透明陰影。取樣點使用直線連接以呈現平均曲線，未額外平滑或擬合；曲線並非列出全部 voxel 的每一個 ECDF 跳躍。主圖保留完整 coupling 範圍，黑框及右下角小圖放大全體平均 ECDF 的 20–80% 對應 coupling 區間。小圖使用同一份平均曲線（SD 模式另含同一份 SD），不重算或排除資料；SD 模式放大圖的縱軸範圍會隨倍數調整。不同 label 的座標範圍可能不同，跨圖比較請先看刻度。此版本未加入逐 coupling 門檻的顯著性標記。

圖上提供 **SVG 向量圖**與 **PNG**下載，variance 模式為 2700×2730、SD 模式為 2700×1770；輸出依目前顯示模式，並包含局部放大圖。

分組延用先前邊界：**[50,60)、[60,70)、[70,80)、80 歲以上**，分別為 471、341、209、43 人。60、70、80 歲進入下一組。每人每個 label 的區域平均值／中位數各做一套分析；不把同一人的多個 voxel 當作多個獨立樣本。KS 比較的是這些摘要值的跨人分布，不是把所有 voxel 混成一組的分布。

| 檢定 | 問題與輸出 |
|---|---|
| Welch 獨立樣本 t-test（雙尾） | 四組的 6 種兩兩比較；t、自由度、平均差 A−B、差值 95% CI、p、q |
| 雙樣本 Kolmogorov–Smirnov（雙尾） | 同一 label、同一摘要方法的兩組分布是否不同；D、p、q；SciPy `method=auto` |
| 單因子 ANOVA | 四組母體平均值是否相同；F、自由度、p、q、η²；顯著代表至少一組不同 |
| Welch ANOVA、Levene | 不要求等變異的 ANOVA 供參考，另以 median-centered Levene 檢查變異數；不依診斷 p 自動切換檢定 |

依要求以**原始 p < 0.05** 標記顯著，恰好 0.05 不顯著。另保留 BH-FDR q：傳統 ANOVA 與 Welch ANOVA 各 50×2＝100 次；t-test 與 KS 各 50×2×6＝600 次，四個檢定集合分別校正。六組比較全部預先計算，不以 ANOVA 是否顯著篩選。`q < 0.05` 和原始 p 的判定分開呈現；原有連續年齡迴歸的 q 與這些新檢定屬不同集合。

ANOVA 比較平均值，**不是完整分布檢定**；傳統 ANOVA 假設獨立、組內常態與等變異。t-test 使用 Welch 版本，不要求兩組等變異。KS 的標準 p 值以連續分布為前提，CSV 的 `ks_ties` 會指出重複值；p≥0.05 不代表分布相同。缺少足夠組員或零變異導致無法檢定時，p／q 留空（JSON 為 null）、顯著旗標為 false，原因放在 `status`；不補值或靜默刪人。FDR 對無法檢定項目保留 p=1 的位置，輸出仍為空值。

分齡統計由伺服器啟動時重新計算，可從平台下載各組描述統計、ANOVA、t-test、KS 與統計報告。

方法文件：[SciPy t-test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html)、[KS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html)、[ANOVA](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f_oneway.html)。

## 原有連續年齡分析範圍

| 項目 | 內容 |
|---|---|
| 個人影像 | `../masked_wm_data_combined_mask/masked_wm_data_combined_mask/*.nii.gz` |
| 年齡 | `../paitient_age_only.csv`，依 subject ID 配對 |
| 共同遮罩 | `../voxel_coverage_results/common_nonzero_mask_100pct.nii` |
| 神經束圖譜 | `../voxel_coverage_results/JHU_labels_common100pct.nii` |
| 名稱 | `../JHU/JHU-labels.xml` |
| 樣本 | 1,064 人；50–91 歲 |
| 共同位置 | 55,146 個 voxel；每處均有 1,064 個有限非零數值 |
| 神經束 | 圖譜中保留的 50 個標籤；Fornix 有 81 個 voxel |

腳本核對每個影像的 shape、affine 及有效 qform／sform；不做重採樣、平滑、補值或任意刪除個別位置。網格一致仍不保證解剖配準準確。

## 統計的意思

每個 voxel 與每條神經束的平均／中位數均使用同一個未調整模型：

```text
coupling = intercept65 + slope10 × ((age − 65) / 10) + error
```

- `slope10`：不同受試者年齡相差 10 歲時，模型估計的 coupling 差異；負值表示較年長者偏低。
- `r`：Pearson 線性相關係數。
- `p`、95% 斜率信賴區間及圖上平均趨勢信賴帶：OLS 係數搭配 HC3 異質變異穩健標準誤，使用大樣本常態近似。信賴帶不是個人的預測範圍；HC3 不會刪除或修正極端值。
- `q`：Benjamini–Hochberg FDR 校正。逐 voxel 在全部 **55,146 個位置**一起校正；神經束將 **50 個標籤 × 平均／中位數＝100 個檢定**一起校正。兩者是各自獨立的檢定集合。畫面切換範圍不改變 q。
- `q < 0.05`：目前這套探索分析的統計證據；不表示因果、疾病診斷或已完成獨立驗證。

本次得到 17,407 個 voxel 與 64 個「神經束 × 摘要方法」檢定的 q < 0.05；後者不是 64 條神經束。結果僅描述此模型與資料，不能用顯著數量判斷模型好壞。

共同遮罩沿用「有限且非零」規則，尚不能區分真零與缺失填零，也不排除腦脊髓液混合或配準誤差。只有年齡，未控制性別、頭動、站點或疾病。橫斷面關係不等於同一個人隨時間變老的變化。常數 voxel 以 r=0、p=q=1 記錄並標記 `constant`，實際上其 r 無法估計。

## 結果檔案

| 檔案 | 用途 |
|---|---|
| `subject_tract_features.csv` | 每人一列；年齡及各神經束平均值、中位數、四分位距 |
| `tract_age_associations.csv` | 每個神經束 × 平均／中位數的統計 |
| `voxel_age_associations.csv` | 固定 voxel 地址、毫米座標、標籤與統計 |
| `voxel_age_slope_per10y.nii` | 每 10 歲 coupling 差異 |
| `voxel_age_pearson_r.nii` | Pearson r 圖 |
| `voxel_age_p_hc3.nii`、`voxel_age_q_fdr.nii` | 未校正 p 與全共同遮罩 FDR q |
| `voxel_age_q_lt005_mask.nii` | q < 0.05 為 1，其餘為 0 |
| `voxel_mean_coupling.nii` | 每個位置跨人平均 coupling |
| `voxel_valid_n.nii` | 當前分析每個位置的有效人數 |
| `analysis_settings.json` | 方法、來源、遮罩雜湊、樣本與檢定集合資訊 |
| `subject_manifest.csv` | 受試者、年齡及本機來源檔案清單 |

除二元顯著遮罩外，統計 NIfTI 在分析範圍外使用 `NaN`，避免被誤認為有效的 0。可用 MRIcron 等軟體作為 overlay 查看。其他 `.npy/.npz/.json` 為介面的必要快取，請保留。

## GitHub 原始碼與本機資料

將本資料夾作為 Git 專案根目錄。`results/` 已列入 `.gitignore`，其中包含個別受試者代碼、精確年齡與 coupling 數值。從 GitHub 取得原始碼後，請從有權使用的本機備份放回 `results/`，或以 `--results` 指定現有資料目錄，再啟動服務。

若後續做 brain-age prediction，年齡是預測目標；特徵選取、標準化、ICA/PCA 與資料衍生遮罩應只在訓練折內建立。此介面目前用全體資料做探索關聯，並非獨立測試集上的腦齡預測成績。
### 常態 Q–Q 圖與 Pearson r

從左欄選擇任一 JHU label（01–50）即可開啟該神經束頁面。四組統計區會顯示該 label 全體受試者及各年齡組的 coupling Q–Q 圖。每人的區域 coupling 使用目前選定的平均值或中位數。橫軸使用 Filliben 位置公式得到的理論標準常態分位數，縱軸使用排序後的實際數值。Pearson r（PPCC）使用全部點計算，虛線為最小平方法擬合線。資料少於三筆或數值全相同時，介面會顯示原因。

介面以 r > 0.99、r > 0.95 作為描述點列直線程度的參考門檻。判讀常態近似時也要檢查兩端的偏離，正式 PPCC 檢定的臨界值依樣本數與顯著水準而異。

Voxel 數的 Q–Q 圖使用 `voxel_coverage_results/subject_coverage_audit.csv` 裡與目前受試者編號及年齡相符的遮罩套用前全白質有限且非零 voxel 數。平台會依序在 `--results` 的上兩層與平台所在專案根目錄尋找這份稽核資料。CSV 若放在其他位置，可用 `--coverage-audit "路徑/subject_coverage_audit.csv"` 直接指定。套用共同遮罩後，同一 label 或全共同遮罩內的每人 voxel 數皆為固定值，因此 r 無法定義。
