# 白質 coupling dashboard

正式程式與網頁已整合至 `../src/coupling_dashboard/`。此資料夾的 Python 程式保留為相容入口，沒有獨立維護第二份統計實作。

請參閱 [完整使用與重建說明](../docs/coupling_dashboard.md) 及 [真實資料分析報告](../docs/coupling_dashboard_report.md)。

在專案根目錄執行：

```powershell
python -m pip install -r requirements.txt
python src/build_coupling_dashboard.py --report-copy docs/coupling_dashboard_report.md
python src/serve_coupling_dashboard.py --open
```

預設輸出為 `../outputs/coupling_dashboard/`。重建需要原始 MRI、年齡 CSV、JHU 圖譜與標籤 XML；舊 results 未包含 ID 順序及驗證 manifest 時須重建。已存在的結果資料夾不會被覆寫，重跑請指定新的 `--output-dir`。

也可繼續雙擊本資料夾的 `啟動介面.cmd`，或從專案根目錄執行 `python coupling_dashboard/serve_dashboard.py --open`。請使用終端機顯示的本機網址；勿直接雙擊 HTML。
