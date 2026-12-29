# 個人 voxel ECDF AUC 分析與盒狀圖

## 目的

把各 JHU label 的 ECDF 下面積由年齡組層級摘要改成受試者層級特徵：
每人每 label 一筆 AUC，再計算各年齡組平均及分布。不可把組平均當成每個人的數值。

## 分析方法

1. 同一 JHU label 使用原有共同遮罩，取得每人的 voxel coupling。
2. 每人一條 ECDF：`F_i(x) = count(v_ij ≤ x) / m_i`。
3. 同一 label 的四組固定使用相同積分範圍 `[L,U]`：沿用 voxel ECDF 圖全體極值外加 1% 邊界；不為每個人或組個別正規化。
4. 精確對階梯 ECDF 積分：`A_i = mean_j(U - clip(v_ij,L,U))`。
   因範圍包住全部 voxel，等價於 `U - mean_j(v_ij)`；不做梯形近似。
5. 正規化 `a_i = A_i / (U-L)`，無單位且介於 0–1；保留原始 AUC。
6. 四組年齡：50–60（含50不含60）、60–70、70–80、80+。
   組平均為所有個人 AUC 的等權算術平均。
7. 每組使用所有個人 AUC 畫盒狀圖，中位數、Q1/Q3、1.5 IQR 鬚線；
   疊加個人點與平均值菱形。同一 label 的四組使用共同 y 軸。

注意：完整範圍 AUC 為區域平均 coupling 的反向線性轉換，不是新的分布形狀特徵。
若共同遮罩令每人 voxel 數相同，平均個人 ECDF 的 AUC 數值也等於 pooled ECDF 的 AUC；
本修改的重要差異是保留每人 AUC 及跨人變異。若進行預測，應僅用訓練資料決定範圍。

## 產生真實圖表（兩種方式）

### 已有通過驗證的 dashboard 快取（不需重跑原始 MRI）

在 repo 根目錄執行：

```powershell
python -m pip install -r requirements.txt
python src/subject_ecdf_auc.py --results outputs/coupling_dashboard --output-dir outputs/subject_auc
```

開啟 `outputs/subject_auc/subject_auc_report.md`。

### 從原始 MRI 完整重建

```powershell
python src/build_coupling_dashboard.py --output-dir outputs/coupling_dashboard_auc
```

開啟 `outputs/coupling_dashboard_auc/subject_auc/subject_auc_report.md`。

## 產出

- `subject_auc_report.md`：計算方法、各 label 的四組統計表及全部圖的相對連結。
- `figures/label_01_group_1.png` 至 `figures/label_50_group_4.png`：
  共 200 張（50 labels × 4 年齡組；若無有效 label，報告註明缺少，不虛構資料）。
- `age_group_auc.csv`：200 筆組別摘要（有效 50 labels 時），含 n、平均 AUC、SD、分位數和鬚線。
- `subject_auc.csv`：每位受試者每 label 一筆原始及正規化 AUC。

原始 MRI、快取及個人層級輸出留在本機 outputs，不加入 Git。
本文件是方法及重現指南；實際含圖報告需以本機資料產生。重跑請選不存在或空的目錄。
