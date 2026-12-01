# Coupling dashboard 修正與完成驗證報告

完成日期：2026-12-01（Asia/Taipei）。正式實作已整合至 `src/coupling_dashboard/`；舊 Python 與 CMD 入口轉呼叫同一份程式。原網頁資產已移入 `src/coupling_dashboard/web/`。

完整方法、100 個區域模型與統計表見 [分析報告](coupling_dashboard_report.md)；操作與重建見 [使用說明](coupling_dashboard.md)。

## 真實資料結果

這次從 1,064 份原始 NIfTI、年齡 CSV、JHU 圖譜與 XML 重新計算，沒有沿用舊統計快取。

| 項目 | 結果 |
|---|---:|
| 受試者 | 1,064 |
| 年齡 | 50–91 歲 |
| [50,60)、[60,70)、[70,80)、80+ 人數 | 471、341、209、43 |
| 共同有效 voxel | 55,146 |
| JHU label | 50 |
| voxel q < .05 | 17,407 |
| 顯著 voxel：正／負斜率 | 9,557／7,850 |
| 區域 × 平均／中位數 q < .05 | 64／100 |
| ANOVA／Welch ANOVA q < .05 | 57／100、57／100 |
| Welch t-test q < .05 | 188／600 |
| KS q < .05 | 154／600 |
| 無法檢定的實際 voxel／分齡檢定 | 0／0 |

64 是「區域 × 摘要方法」的檢定數；188 和 154 也包含不同組對及兩種摘要方法，不能解讀成獨立神經束數。

方向依區域而異。例如 Fornix（label 6）的個人區域平均 coupling，每 10 歲斜率為 −0.0572062，95% CI [−0.0644048, −0.0500077]、Pearson r=−0.406734、q=5.32534×10⁻⁵³；Body of corpus callosum（label 4）平均值模型斜率為 +0.0132872、q=1.04364×10⁻¹⁰。這些是未調整共變項的跨人關聯。

KS 的 600 個組對中，2 個有重複值。程式保留 `ks_ties` 旗標，沒有將標準 KS p 值改稱為已做重複值校準的結果。

## 已修正的問題

1. **重現流程**：新增原始影像到共同遮罩、矩陣、摘要、回歸、檢定、NIfTI、圖表與報告的一鍵建置。
2. **受試者對應**：區域矩陣和 voxel 矩陣均保存 ID；載入時核對 ID 和列順序。
3. **快取一致性**：SHA256 保護輸出；服務啟動時從矩陣重算區域平均／中位數、全部回歸／HC3／BH。
4. **統計完整性**：保留傳統 ANOVA 的自由度，另輸出 Welch ANOVA 自己的兩個自由度。
5. **無效資料**：Q–Q 拒絕非有限或非一維輸入；常數、缺組、樣本不足等保留原因。JSON null 不會被前端判為顯著。
6. **工程問題**：關閉 Windows memory-map、缺少下載時回傳明確錯誤，修正非完整圖譜的預設 label 選擇。

## 驗證結果

| 檢查 | 結果 |
|---|---|
| 全部 repository unittest | **68 項通過**，其中新增 dashboard 測試 11 項 |
| HC3 獨立矩陣公式 | 153 個代表 voxel、全部 100 個區域模型通過；voxel 依每個標籤含 0 抽取首／中／末位置 |
| 全部回歸數值重算 | 55,146 voxel 與 100 個區域模型於載入驗證通過；這部分共用正式計算函式 |
| BH 獨立排序公式 | voxel 與區域兩個完整回歸家族通過 |
| Welch、傳統 ANOVA、t-test、KS D | 合成資料與獨立公式／直接 ECDF 計數核對通過 |
| ECDF、variance、SD、盒狀圖、Q–Q | 數值與邊界測試通過；所有 50 個區域診斷檢查通過 |
| NIfTI | 7 張主要統計／顯著圖與矩陣數值、affine、範圍外 NaN／0 核對通過 |
| 圖檔與 ZIP | 200 PNG CRC／格式、50 SVG XML、ZIP 所有成員通過 |
| 真實資料 HTTP smoke test | 16 個頁面、靜態資產、API、報告／CSV／ZIP 下載通過 |
| 前端 JavaScript | `node --check` 通過；尚未做瀏覽器互動自動測試 |
| 圖形人工檢視 | Fornix 盒狀圖／個人 ECDF、回歸／五個 Q–Q panel 已查看 |
| Git diff 空白檢查 | `git diff --check` 通過 |

## 產出的檔案

`outputs/coupling_dashboard/` 共約 669.5 MB，包含：

- 逐 voxel 與逐區域連續年齡統計 CSV、每人區域特徵 CSV。
- 四組描述統計、ANOVA、Welch t-test、KS 的完整 CSV／JSON／Markdown。
- 共同遮罩、圖譜與 7 張主要 NIfTI 統計圖。
- 200 PNG、50 SVG、50 份 `diagnostics/label_XX.json`，以及 152 個成員的個人平均圖／CSV ZIP。
- subject ID、來源影像 SHA256、分析設定與版本、輸出驗證 manifest。

機器可讀的驗證紀錄位於：

- `outputs/coupling_dashboard_checks/unittest.log`
- `outputs/coupling_dashboard_checks/independent_audit.json`
- `outputs/coupling_dashboard_checks/real_api.json`

個別資料與大型輸出已由 `outputs/` 的 Git ignore 規則保留在本機。

## 代表圖

以下連結依賴本機輸出目錄，原始碼倉庫不包含個別受試者圖檔。

![Fornix：個人平均 coupling、四組盒狀圖與累積人數比例](../outputs/coupling_dashboard/plots/label_06_subject_means.png)

![Fornix：年齡回歸、全體及四組常態 probability plots](../outputs/coupling_dashboard/plots/label_06_mean_regression_qq.png)

![Fornix：平均 voxel ECDF、跨人 SD 與樣本 variance](../outputs/coupling_dashboard/plots/label_06_voxel_ecdf.png)

## 研究限制

未提供性別、頭動、站點、疾病等配對資料，因此沒有新增共變項調整，也沒有非線性模型、縱向分析或預測驗證。共同非零遮罩無法區分真零與缺失填零，網格一致也不證明配準正確。HC3 處理的是標準誤對異質變異的穩健性，沒有刪除極端值。這些限制已保留於完整分析報告。
