"""Tricubic Catmull–Rom interpolation of a scalar 3D volume.

Tensor product of cubic Hermite interpolants with central-difference tangents.
Coordinates follow raw MRIDATA.mri_array / NIfTI (i, j, k), starting at zero.
This interpolates continuous scalar values, NEVER categorical atlas label IDs.
"""

import argparse
from pathlib import Path

import numpy as np


def _weights(t):
    """Weights for samples at floor(x) + [-1, 0, 1, 2]."""
    t2, t3 = t*t, t*t*t
    return np.stack((-0.5*t+t2-0.5*t3,
                     1-2.5*t2+1.5*t3,
                     0.5*t+2*t2-1.5*t3,
                     -0.5*t2+0.5*t3), axis=-1)


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _affine_matrix(affine):
    affine = np.asarray(affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
        raise ValueError("affine must be a finite 4 x 4 matrix")
    if not np.allclose(affine[3], [0, 0, 0, 1], atol=1e-12, rtol=0):
        raise ValueError("Expected an affine, not a projective transformation")
    try:
        inverse = np.linalg.inv(affine)
    except np.linalg.LinAlgError as error:
        raise ValueError("affine must be invertible") from error
    return affine, inverse


def tricubic_interpolate(volume, coordinates_ijk, *, valid_mask=None,
                         bounds="nan", chunk_size=32768):
    """Evaluate a 3D scalar field at fractional, zero-based image coordinates.

    Parameters
    ----------
    volume : real numeric array, shape (I, J, K)
        Zero is a legitimate scalar value unless excluded with valid_mask.
    coordinates_ijk : array, shape (..., 3)
        Last axis is (i, j, k), NOT (x_mm, y_mm, z_mm). A single (3,) point
        returns a zero-dimensional array. All coordinates must be finite.
    valid_mask : optional bool array with the volume's shape
        False excludes a sample. If ANY sample with nonzero interpolation
        weight is excluded or nonfinite, the result is NaN. No renormalizing,
        filling holes, or borrowing values from a different atlas area.
    bounds : {"nan", "raise", "nearest"}
        Treatment of query points outside [0, shape-1]. Default returns NaN.
        For in-domain queries, the 4-point neighborhood is always extended
        by repeating the nearest edge sample. "nearest" also clamps queries.
    chunk_size : positive int
        Maximum points per working batch; the entire output still uses memory.

    Returns
    -------
    float64 array, shape coordinates_ijk.shape[:-1]
        Interpolates original grid points exactly (within floating precision),
        with C1 continuity in the volume interior. No monotonicity, positivity,
        or range preservation is guaranteed; overshoot is intentionally kept.
    """
    volume = np.asarray(volume)
    if volume.ndim != 3 or any(size == 0 for size in volume.shape):
        raise ValueError("volume must be a nonempty 3D array")
    if volume.dtype.kind not in "buif":
        raise ValueError("volume must contain real numeric scalar values")
    coordinates = np.asarray(coordinates_ijk, dtype=np.float64)
    if coordinates.ndim == 0 or coordinates.shape[-1] != 3 or not np.all(np.isfinite(coordinates)):
        raise ValueError("coordinates must have shape (..., 3) and finite values")
    if bounds not in ("nan", "raise", "nearest"):
        raise ValueError("bounds must be 'nan', 'raise', or 'nearest'")
    chunk_size = _positive_integer(chunk_size, "chunk_size")
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != volume.shape:
            raise ValueError("valid_mask must match volume.shape")
    points = coordinates.reshape(-1, 3)
    result = np.full(len(points), np.nan, dtype=np.float64)
    maximum = np.array(volume.shape)-1
    offsets = np.arange(-1, 3)
    for start in range(0, len(points), chunk_size):
        query = points[start:start+chunk_size]
        outside = np.any((query < 0) | (query > maximum), axis=1)
        if bounds == "raise" and np.any(outside):
            raise ValueError("Query coordinates outside the volume")
        # Clip before floor / int conversion, including arbitrarily far queries.
        query = np.clip(query, 0, maximum)
        base = np.floor(query).astype(np.intp)
        weights = _weights(query-base)  # (points, axes, four neighbors)
        indices = np.clip(base[:, :, None]+offsets, 0, maximum[None, :, None])
        accumulated = np.zeros(len(query), dtype=np.float64)
        invalid = outside.copy() if bounds == "nan" else np.zeros(len(query), dtype=bool)
        for i in range(4):
            for j in range(4):
                for k in range(4):
                    weight = weights[:, 0, i]*weights[:, 1, j]*weights[:, 2, k]
                    active = weight != 0
                    if not np.any(active):
                        continue
                    index = (indices[active, 0, i], indices[active, 1, j], indices[active, 2, k])
                    samples = volume[index].astype(np.float64)
                    good = np.isfinite(samples)
                    if valid_mask is not None:
                        good &= valid_mask[index]
                    # Zero-weight missing samples do not contaminate exact knots.
                    invalid[active] |= ~good
                    accumulated[active] += weight[active]*np.where(good, samples, 0)
        accumulated[invalid] = np.nan
        result[start:start+len(query)] = accumulated
    return result.reshape(coordinates.shape[:-1])


def tricubic_world(volume, coordinates_mm, affine, **kwargs):
    """Evaluate at world (x,y,z) mm positions, respecting the complete affine."""
    _, inverse = _affine_matrix(affine)
    coordinates = np.asarray(coordinates_mm, dtype=np.float64)
    if coordinates.ndim == 0 or coordinates.shape[-1] != 3:
        raise ValueError("coordinates_mm must have shape (..., 3)")
    ijk = coordinates @ inverse[:3, :3].T + inverse[:3, 3]
    return tricubic_interpolate(volume, ijk, **kwargs)


def resample_tricubic(volume, affine, factor=2, *, valid_mask=None, chunk_size=32768):
    """Densify each axis by integer factor, preserving original voxel centers.

    For source shape (I,J,K), result shape is ((I-1)*factor+1, ...).
    Thus source and target FIRST/LAST voxel centers coincide in world space.
    Affine columns are divided by factor; its translation remains unchanged.
    This preserves the center-to-center span, not outer voxel-face extent.
    Only densification is supported; this is not an anti-aliased downsampler.
    """
    factor = _positive_integer(factor, "factor")
    chunk_size = _positive_integer(chunk_size, "chunk_size")
    affine, _ = _affine_matrix(affine)
    volume = np.asarray(volume)
    # Validate all interpolation arguments even for a single-voxel volume.
    tricubic_interpolate(volume, np.zeros((0, 3)), valid_mask=valid_mask, chunk_size=chunk_size)
    shape = tuple((np.array(volume.shape)-1)*factor+1)
    count = int(np.prod(shape))
    result = np.empty(count, dtype=np.float64)
    for start in range(0, count, chunk_size):
        stop = min(count, start+chunk_size)
        coordinates = np.column_stack(np.unravel_index(np.arange(start, stop), shape))/factor
        result[start:stop] = tricubic_interpolate(volume, coordinates, valid_mask=valid_mask,
                                                bounds="raise", chunk_size=chunk_size)
    target_affine = affine.copy()
    target_affine[:3, :3] /= factor
    return result.reshape(shape), target_affine


def main():
    parser = argparse.ArgumentParser(description="Plot a scalar MRI slice before and after tricubic interpolation.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--factor", type=int, default=2)
    parser.add_argument("--exclude-zero", action="store_true", help="Treat scalar zero as missing")
    parser.add_argument("--chunk-size", type=int, default=32768)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve() or args.output.suffix.lower() not in (".jpg", ".jpeg"):
        parser.error("--output must be a separate .jpg or .jpeg file")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib

    image = nib.load(args.input)
    volume = image.get_fdata()
    valid = np.isfinite(volume) & (volume != 0) if args.exclude_zero else np.isfinite(volume)
    if not valid.any():
        parser.error("Input has no valid scalar values")
    dense, _ = resample_tricubic(volume, image.affine, args.factor, valid_mask=valid, chunk_size=args.chunk_size)
    z = volume.shape[2] // 2
    extent = (0, max(volume.shape[0] - 1, 1), 0, max(volume.shape[1] - 1, 1))
    spacing = nib.affines.voxel_sizes(image.affine)
    finite = volume[valid]
    vmin, vmax = finite.min(), finite.max()
    fig, axes = plt.subplots(1, 2, figsize=(9, 5), layout="constrained")
    for ax, plane, title in zip(axes, (np.where(valid[:, :, z], volume[:, :, z], np.nan), dense[:, :, z * args.factor]),
                                ("Original", f"Tricubic ×{args.factor}")):
        plotted = ax.imshow(plane.T, origin="lower", extent=extent, interpolation="nearest", cmap="gray",
                            aspect=spacing[1] / spacing[0], vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_axis_off()
    fig.colorbar(plotted, ax=axes, shrink=.8)
    fig.suptitle(f"Axial slice {z}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
