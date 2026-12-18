# 白質 coupling dashboard：整合、重建與驗證

正式程式位於 `src/coupling_dashboard/`。舊 `coupling_dashboard/*.py` 已改為相容入口，呼叫同一份正式實作；服務只讀取 `src/coupling_dashboard/web/` 的網頁。

## 使用

在專案根目錄執行：

```powershell
python -m pip install -r requirements.txt
python src/build_coupling_dashboard.py --report-copy docs/coupling_dashboard_report.md
python src/serve_coupling_dashboard.py --open
```

預設從專案上一層讀取 `masked_wm_data_combined_mask/`、`paitient_age_only.csv`、`JHU_ICMB_labels/JHU-ICBM-labels-2mm.nii.gz` 與 `JHU_ICMB_labels/JHU-labels.xml`，輸出到 `outputs/coupling_dashboard/`。可透過 `--data-dir`、`--age-csv`、`--atlas`、`--label-xml`、`--output-dir` 指定其他路徑。

重跑請用新的空資料夾；程式會拒絕混入既有輸出：

```powershell
python src/build_coupling_dashboard.py --output-dir outputs/coupling_dashboard_new
python src/serve_coupling_dashboard.py --results outputs/coupling_dashboard_new --open
```

舊快取缺少受試者順序與驗證 manifest 時，必須從原始影像重建。`--no-plots` 可略過批次圖與 ZIP，但仍產生所有數值診斷；此模式不提供全部圖檔 ZIP 下載。

## 程式分工

| 檔案（位於 src） | 工作 |
|---|---|
| `build_coupling_dashboard.py` | 一鍵分析入口 |
| `serve_coupling_dashboard.py` | 本機介面入口，只監聽 127.0.0.1 |
| `audit_coupling_dashboard.py` | 獨立 HC3／BH、NIfTI 與圖檔完整性稽核 |
| `coupling_dashboard/pipeline.py` | ID／年齡配對、網格驗證、共同遮罩、特徵、CSV／NIfTI、版本與來源紀錄 |
| `coupling_dashboard/associations.py` | OLS、HC3 共變異矩陣、常態近似推論、Pearson r、完整家族 BH |
| `coupling_dashboard/group_statistics.py` | 四組描述統計、傳統／Welch ANOVA、Levene、六組 Welch t-test／KS、分別 BH |
| `coupling_dashboard/subject_distributions.py` | 個人區域平均值的盒狀圖統計 |
| `coupling_dashboard/voxel_ecdf.py` | 個人 voxel ECDF、等權組平均、跨人樣本 variance／SD |
| `coupling_dashboard/normal_qq.py` | Filliben 常態 probability plot 與 PPCC r |
| `coupling_dashboard/reporting.py` | 全部數值診斷、批次圖、ZIP、完整 Markdown 報告 |
| `coupling_dashboard/validation.py` | 檔案雜湊、ID／座標、區域摘要及全部回歸重算驗證 |

## 這次修正

- 補上原始 NIfTI 到全部 dashboard 結果的可重現流程。
- coupling 矩陣和區域矩陣均保存 subject ID；必須與 overview 的列順序完全相同。
- 所有顯示值與檢定共用 float64 矩陣，避免不同精度／不同版本的摘要與散點互相矛盾。
- 每個影像核對 shape、affine、有效 qform／sform；沒有靜默重採樣。
- 來源影像、年齡表、圖譜與 XML 保存 SHA256；兩次讀取間核對來源未變。
- 服務啟動時驗證結果雜湊，再從矩陣重算區域摘要、所有 HC3／OLS 與 BH；錯置或改壞結果時停止。
- Welch ANOVA 補上 `welch_df_between`、`welch_df_within`，與傳統 ANOVA 自由度分開。
- Q–Q 拒絕非一維／非有限輸入；不足三人或常數保留原因。
- 無法推論狀態明確保存；JSON 以 null 表示無法估計的推論值，介面不將 null 判為顯著。
- 修正 Windows memory-map 關閉、缺少下載檔案的錯誤回應，以及沒有 label 6 時的初始選擇。
- 新增 `tests/test_coupling_dashboard.py` 的公式與端到端測試。

## 結果與讀圖

完整結果見 [本次分析報告](coupling_dashboard_report.md)，驗證紀錄與圖例見 [完成驗證報告](coupling_dashboard_validation.md)。個別資料與大型輸出保留在 `outputs/coupling_dashboard/`，已被 Git 忽略。

- 散點圖每點代表一人；區域平均／中位數切換控制回歸、Q–Q 與分齡檢定。
- 個人平均值盒狀圖及累積人數比例固定使用每人區域平均 coupling。
- voxel ECDF 先對每個人計算，再在年齡組內等權平均。SD 是跨人比例的樣本 SD，沒有除以 √n，不是 CI。
- 每人平均 coupling 圖的右側 ECDF 下方列四組 AUC：依共用 coupling 軸的範圍，對階梯 ECDF 精確積分；同時列出原始 AUC（coupling 單位）及範圍正規化 AUC（原始 AUC ÷ 範圍寬度，無單位、0–1），不做 z-score。完整範圍內 AUC 等於範圍上限減去該組平均值，所以它主要是組平均位置的反向轉換，不保留完整分布形狀。年齡組表是描述摘要，不可直接作為個人年齡預測特徵；模型應使用每位受試者的神經束 coupling 特徵。
- KS 檢定比較每人的區域摘要值分布，並非直接對平均 voxel ECDF 做檢定。
- 四組為 [50,60)、[60,70)、[70,80)、[80,∞)。60、70、80 歲各進下一組。
- 原始 p 與 BH q 的顯著判定均為嚴格小於 .05；95% 平均差 CI、Levene p 未校正。
- OLS/HC3 的推論採常態近似，保持 dashboard 原方法；既有 `src/voxel_age_association.py` 使用 t(n−2) 與不同缺失規則，屬另一套分析，不應混用快取。
- 模型沒有性別、頭動、站點等共變項；此資料不支援憑空補上調整分析。

## 驗證

```powershell
python -m unittest discover -s tests -p test_coupling_dashboard.py -v
python -m unittest discover -s tests -v
node --check src/coupling_dashboard/web/app.js
python src/audit_coupling_dashboard.py --results outputs/coupling_dashboard --output outputs/coupling_dashboard_checks/independent_audit.json
```

新增測試涵蓋獨立矩陣 HC3、Welch F／t／自由度、傳統 ANOVA、手算 BH、KS D、ECDF 直接計數、盒狀圖極值保留、Q–Q、常數／空組、ID 順序與改壞快取，以及合成 NIfTI 到 HTTP API。啟動驗證與正式模型共用計算函式；公式正確性另由獨立 oracle 測試核對。
