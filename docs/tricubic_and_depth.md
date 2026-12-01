# Tricubic 內插與區域深度

## 深度用在哪裡：Label 4 範例

![Label 4 的原始 voxel 深度與對應 3D 位置](figures/label4_depth_significance.png)

先看左圖橫軸：每個點到 Label 4 重建表面的距離以 **mm** 表示，越往右越深入。右圖顯示同一批原始 voxel 的空間位置；顏色代表八個空間區塊，並不是深度。縱軸的年齡顯著性由另一個統計流程計算，沒有參與表面重建。

本圖展示深度在實際分析的用途，並非 Tricubic 精度測試圖。幾何流程是 **signed EDT → Tricubic 加密距離場 → 零等值面 → 點到三角形表面的最短距離**。加密的是重建表面，不會新增受試者、統計用 voxel 或實際解剖解析度。解析平面、獨立最佳化及完整網格距離等驗證見下文。

[回到圖文導覽](README.md) · [深度與年齡差異圖的完整解讀](voxel_depth_age_significance.md)。

## 完整深度流程（已實作）

`src/voxel_depth.py` 接續既有 `src/tricubic.py`，完成從二元 label 遮罩到原始
voxel 深度的計算。`voxel_label_analysis.py` 將深度與年齡組統計畫成 JPEG。

1. `mask = (atlas == K)`，所有不同標籤包含 0 都算區域外。
2. 在原始完整網格計算 `phi = EDT(mask) - EDT(~mask)`，內正外負，採實際 mm 軸距。
   這是帶正負號的離散距離場，不是已知連續表面的精確 signed distance。
3. 取區域外加兩個來源 voxel 的 halo，呼叫既有 `resample_tricubic` 加密 phi。
   預設 factor=4，因此目前 2 mm atlas 的細網格間距為 0.5 mm。
4. 以固定、相容的六個 tetrahedra 分割每個細格，重建 `phi=0` 的三角表面。
   內插的是距離場，不是 JHU 的類別編號。輸出網格近似 Tricubic 零等值面。
5. 把表面與原始 voxel 中心轉到 mm 空間，求點到三角形的最近位置與距離。
   包含三角形內部、邊與頂點。KD-tree 只用於安全篩選候選三角形。

對原始 voxel 中心 p，輸出 `depth_mm = min_{q in mesh} ||p-q||₂`，越大越深入。
沒有使用「EDT 減 1 mm」或「最近頂點距離」。加速查詢先取得最近頂點距離 U，
此為表面距離上界；若三角形有更近的點，其中心一定在 U + Rmax 以內，Rmax 是
所有三角形中心到頂點的最大距離，因此安全篩選後仍評估所有可能更近的三角形。

```powershell
python src/voxel_label_analysis.py --label 6 --depth-factor 4
python src/voxel_label_analysis.py --label 11 --depth-factor 4
# 獨立計算幾何，不需個人 MRI：
python src/voxel_depth.py --labels 6 11 --factor 4
```

```python
from voxel_depth import calculate_depth

result = calculate_depth(atlas_data == 6, atlas_affine, factor=4)
depths = result["depth_mm"]  # 對應 coordinates_ijk0，依 k,j,i 排序。
nearest = result["nearest_surface_mm"]
```

熱圖存入 `outputs/voxel_labels/label_K/voxel_age_heatmap.jpg`。獨立幾何模式將三個剖面的深度圖存入
`outputs/voxel_depth/label_K_depth.jpg`。

影像外採未知，不補 0、不補表面；碰到影像邊界的區域會標記於 metadata。
旋轉、翻轉與非等向性軸距皆可處理；EDT 不能正確表示 shear 的度量，故明確拒絕
含 shear 的 affine。表面距離對輸出 mesh 精確，對連續 Tricubic 等值面則有取樣誤差；
更密的網格不代表更高的解剖解析度。深度描述的是 atlas 標籤區域，不是單根軸突。

測試包括解析平面、已知三角形內部／邊／頂點、獨立受限最佳化比對、加速與全網格
查詢比對、旋轉翻轉、非等向軸距、影像邊界不補表面，以及讀寫與既有統計整合。

## 已實作的內插

`src/tricubic.py` 實作規則格點的 **Catmull–Rom 型 Tricubic**，相當於以中央差分
估計端點斜率的三次 Hermite 內插，沿 i、j、k 三軸做張量積。
每一軸使用 4 個樣本，因此每個查詢位置最多使用 4 × 4 × 4＝64 個 voxel。
這是局部、C1 連續的內插，不是要求全域 C2 連續的三次 B-spline。

令 t 為查詢位置在某一格內的相對位置（0 ≤ t ≤ 1），四個樣本位於
floor(x) + [-1, 0, 1, 2]，權重為：

```text
w[-1] = -0.5t + t² - 0.5t³
w[ 0] = 1 - 2.5t² + 1.5t³
w[ 1] = 0.5t + 2t² - 1.5t³
w[ 2] = -0.5t² + 0.5t³

f(i,j,k) = Σa Σb Σc wa(ti) wb(tj) wc(tk) V[base_i+a, base_j+b, base_k+c]
```

演算法保留原始格點數值；只估計格點間的數值，不增加實際量測解析度。
可能產生負值或超出鄰近樣本最大值的 overshoot，程式不自動裁切或正規化。
連續標量（耦合值、距離場）可內插，**atlas 標籤編號不可內插**：
例如 label 6 與 label 11 的中間不是 label 8.5。
若需把標籤對齊較密網格，可先採最近鄰重採樣，保持離散類別。

### Python API

```python
import nibabel as nib
import numpy as np
from MRI_loader import MRIDATA
from tricubic import tricubic_interpolate, tricubic_world, resample_tricubic

image = nib.load("subject.nii.gz")
data = MRIDATA("subject.nii.gz").mri_array

# 使用原始、從 0 起算的 (i,j,k)，不套用 class 的 X 翻轉。
value = tricubic_interpolate(data, [40.25, 50.5, 20.75])

# 完整 affine 包含方向、縮放、旋轉與 shear。
world_value = tricubic_world(data, [10.0, -30.0, 20.0], image.affine)

# 若目前 MRI 分析仍把數值 0 排除，可明確提供遮罩。
# 任一非零權重樣本無效 => 輸出 NaN，不以背景值填入。
valid = np.isfinite(data) & (data != 0)
masked_value = tricubic_interpolate(data, [40.25, 50.5, 20.75], valid_mask=valid)

# 每軸加密 2 倍；原本 2 mm 的軸向取樣變成 1 mm。
dense, new_affine = resample_tricubic(data, image.affine, factor=2, valid_mask=valid)
```

`valid_mask` 也可限制只能使用指定 label 內的數值。嚴格要求完整有效鄰域會讓
區域邊界附近或很細的區域產生 NaN，這是明確保留的缺測，不會偷偷混入其他區域。
預設不提供遮罩時，數值 0 是有效標量；NaN／Inf 則不參與任何有效內插。
權重恰為 0 的無效樣本不會污染原始格點的精確取值。

超出影像的查詢預設回傳 NaN；可用 `bounds="raise"` 或 `bounds="nearest"`。
影像內查詢所需的格點鄰域若超過陣列邊界，採重複邊界樣本延伸。
`chunk_size` 控制工作批次大小，輸出的完整陣列仍需要記憶體。

### 終端機

```powershell
python src/tricubic.py --input subject.nii.gz --output outputs/tricubic/subject_interpolation.jpg --factor 2 --exclude-zero
```

使用 `MRIDATA.mri_array` 讀值，輸出浮點 NIfTI 與設定 JSON，禁止輸入輸出同一路徑。
加密後 shape 是 `(原 shape - 1) * factor + 1`，原始首尾 voxel 中心保持對齊，
affine 的前三欄除以 factor，平移不變；外側 voxel 面的涵蓋範圍不保證相同。
`--exclude-zero` 是耦合值的數值遮罩設定，與 atlas 的 label 0 是不同概念。
耦合值與其年齡統計仍保留原始資料；熱圖的幾何深度已改用上述內插表面計算。

## 如何定義連續「深度」

目前有 JHU 區域標籤，最直接可計算的是 **voxel 到該標籤區域邊界的距離**，
不能從這份 atlas 得到單一實際神經纖維的表面。建議先以 mm 為單位，越大越深入。
指定 label K 時，`mask = (atlas == K)`；所有 `atlas != K` 都是區域外，包含 label 0。
分別分析相鄰兩個標籤時，兩者之間的界面會被算為邊界；如想研究整個聯合纖維束，
應先把該纖維束的標籤合併成一個 mask。

### 第一階段：原始格點的歐氏距離轉換（EDT）

```python
from scipy.ndimage import distance_transform_edt
import nibabel as nib
import numpy as np

atlas_image = nib.load("JHU-ICBM-labels-2mm.nii.gz")
mask = np.asarray(atlas_image.dataobj) == 6
axes = atlas_image.affine[:3, :3]
spacing_mm = np.linalg.norm(axes, axis=0)

# EDT 的 sampling 只描述軸距，須確認軸彼此正交；旋轉與翻轉不影響距離。
unit_axes = axes / spacing_mm
if not np.allclose(unit_axes.T @ unit_axes, np.eye(3), atol=1e-6):
    raise ValueError("有 shear 的座標需要完整世界座標表面距離方法")
if not mask.any() or mask.all():
    raise ValueError("需要同時存在區域內及區域外 voxel")
distance_to_outside_center_mm = distance_transform_edt(mask, sampling=spacing_mm)
distance_to_outside_center_mm[~mask] = np.nan
```

這個方法計算到最近「區域外 voxel 中心」的距離，快速且定義清楚。
對目前 2 mm 的影像，緊鄰區域外 voxel 的位置常得到 2 mm，**不是到實際交界面的 0 mm**。
可先用它比較相對深淺，並把欄名寫成「距區域外 voxel 中心（mm）」。
它直接在原始 atlas 上計算，不需先做 Tricubic。後續可將距離場用於顯示內插；
這不會使邊界位置比原始 2 mm 標籤更準確。距離場在最近表面改變處也可能有折角，
不必強求每處都平滑。

### 第二階段：到連續區域表面的最短距離

如果希望「表面深度＝0 mm」，可對二元 mask 用 marching cubes 取 0.5 等值面，
將三角網格的頂點轉到完整 affine 的 mm 空間，再計算每個原始 voxel 中心到
**三角形表面**的最短距離。僅找最近的網格頂點會高估距離，不能取代點到三角形距離。
這個方法以重建的表面為基準；0.5 等值面本身仍是離散標籤的幾何近似。
不建議對 EDT 結果一律減 1 mm，因為斜向、彎曲與不同 voxel 尺寸時並不正確。

若 mask 接觸影像外側，必須先定義影像外是「區域外」還是「未知」，再決定 padding
或截斷表面的處理。目前中心／邊緣程式是忽略影像外，不應無聲改變此規則。

建議先保留原始 voxel 作為統計單位，以連續深度色條取代分類欄；之後可畫
「深度（mm）× 平均耦合值」，疊上四個年齡組。加密內插後的點彼此相依，
不要當成更多獨立 voxel 或受試者計算樣本數。

參考：[PBRT Catmull–Rom 實作](https://www.pbr-book.org/3ed-2018/Light_Transport_I_Surface_Reflection/Sampling_Reflection_Functions)、
[SciPy EDT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html)、
[scikit-image marching cubes](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.marching_cubes)。
