"""Voxel depth to a reconstructed label surface in world millimeters.

Signed EDT -> existing tricubic Catmull-Rom -> zero isosurface via marching
tetrahedra -> closest point on triangles. No extra mesh package is required.
The distance is exact to the reconstructed piecewise-planar mesh, which approximates
the interpolated surface; anatomical accuracy remains limited by the atlas.
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from tricubic import resample_tricubic, _affine_matrix, _positive_integer
from voxel_histograms import PROJECT_DIR


def zero_surface(field, affine):
    """Triangulate a zero isosurface with a consistent six-tetrahedron split.

    Only existing grid cells are considered: no artificial outside padding or
    caps at image faces. Vertices are returned in world mm, not image indices.
    Triangle winding is not used by the unsigned distance calculation.
    """
    field = np.asarray(field, dtype=np.float64)
    affine, _ = _affine_matrix(affine)
    if field.ndim != 3 or min(field.shape) < 2 or not np.isfinite(field).all():
        raise ValueError("Surface field must be a finite 3D array with axes >= 2")
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
    views = [field[tuple(slice(int(c), int(c)+size-1) for c, size in zip(corner, field.shape))] for corner in corners]
    low, high = views[0].copy(), views[0].copy()
    for view in views[1:]:
        np.minimum(low, view, out=low)
        np.maximum(high, view, out=high)
    cells = np.argwhere((low < 0) & (high >= 0))
    if not len(cells):
        raise ValueError("No zero-crossing cells; cannot reconstruct a boundary")
    positions = cells[:, None, :] + corners
    values = field[tuple(positions.transpose(2, 0, 1))]
    parts = []
    tetrahedra = [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7],
                  [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]]
    for tetra in tetrahedra:
        tetra_values, tetra_positions = values[:, tetra], positions[:, tetra]
        cases = ((tetra_values >= 0) * np.array([1, 2, 4, 8])).sum(axis=1)
        for case in range(1, 15):
            selected = cases == case
            if not np.any(selected):
                continue
            v, p = tetra_values[selected], tetra_positions[selected]
            inside = [i for i in range(4) if case & (1 << i)]
            outside = [i for i in range(4) if not case & (1 << i)]
            def crossing(a, b):
                t = -v[:, a] / (v[:, b]-v[:, a])
                return p[:, a]+t[:, None]*(p[:, b]-p[:, a])
            if len(inside) in (1, 3):
                single, other = (inside, outside) if len(inside) == 1 else (outside, inside)
                parts.append(np.stack([crossing(single[0], b) for b in other], axis=1))
            else:
                a, b = inside
                c, d = outside
                ac, ad, bc, bd = crossing(a, c), crossing(a, d), crossing(b, c), crossing(b, d)
                parts.extend([np.stack([ac, ad, bc], axis=1), np.stack([ad, bd, bc], axis=1)])
    triangles = np.concatenate(parts)
    triangles = triangles @ affine[:3, :3].T + affine[:3, 3]
    # Remove zero-area triangles caused by exact zeros at lattice points.
    area2 = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]), axis=1)
    triangles = triangles[area2 > 1e-12]
    if not len(triangles):
        raise ValueError("Reconstructed surface has no nondegenerate triangles")
    vertices, indices = np.unique(np.round(triangles.reshape(-1, 3), 12), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3)
    return vertices, faces


def closest_points_on_triangles(point, triangles):
    """Closest points on nondegenerate triangles, including edges and interiors."""
    point, triangles = np.asarray(point, dtype=float), np.asarray(triangles, dtype=float)
    if point.shape != (3,) or triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles):
        raise ValueError("Expected one point (3,) and nonempty triangles (N,3,3)")
    if not np.isfinite(point).all() or not np.isfinite(triangles).all():
        raise ValueError("Point and triangles must be finite")
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac, ap = b-a, c-a, point-a
    normals = np.cross(ab, ac)
    determinant = np.einsum("ij,ij->i", normals, normals)
    if np.any(determinant <= 1e-24):
        raise ValueError("Degenerate triangles are not supported")
    signed_numerator = np.einsum("ij,ij->i", ap, normals)
    projected = point - (signed_numerator/determinant)[:, None]*normals
    aq = projected-a
    dot = lambda u, v: np.einsum("ij,ij->i", u, v)
    ab2, ac2, abac = dot(ab, ab), dot(ac, ac), dot(ab, ac)
    u = (ac2*dot(ab, aq)-abac*dot(ac, aq))/determinant
    v = (ab2*dot(ac, aq)-abac*dot(ab, aq))/determinant
    inside = (u >= 0) & (v >= 0) & (u+v <= 1)
    candidates = []
    for first, last in ((a, b), (b, c), (c, a)):
        direction = last-first
        t = np.clip(dot(point-first, direction)/dot(direction, direction), 0, 1)
        candidates.append(first+t[:, None]*direction)
    candidates = np.stack(candidates, axis=1)
    edge_distance2 = np.sum((candidates-point)**2, axis=2)
    nearest = candidates[np.arange(len(triangles)), np.argmin(edge_distance2, axis=1)]
    nearest[inside] = projected[inside]
    return nearest


def surface_distances(points_mm, vertices_mm, faces, *, accelerated=True):
    """Return exact distances and closest points to the supplied triangle mesh.

    KD trees ONLY prune candidates. Nearest vertex distance U is an upper bound.
    A triangle closer than U must have centroid distance <= U + Rmax, where Rmax
    bounds all triangle centroid-to-vertex distances. Every such triangle is
    evaluated, so this does not approximate distance by vertices or centroids.
    accelerated=False is an exhaustive reference for verification.
    """
    points, vertices, faces = np.asarray(points_mm, dtype=float), np.asarray(vertices_mm, dtype=float), np.asarray(faces)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("points_mm must be finite (N,3)")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("vertices_mm must be finite (V,3)")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in "iu":
        raise ValueError("faces must be nonempty integer (F,3)")
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError("Mesh face index out of range")
    triangles = vertices[faces]
    closest_points_on_triangles(np.zeros(3), triangles[:1])
    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles-centers[:, None, :], axis=2).max(axis=1)
    maximum_radius = float(radii.max())
    if accelerated:
        vertex_tree, center_tree = cKDTree(vertices), cKDTree(centers)
        upper = vertex_tree.query(points)[0]
    distances, closest = np.empty(len(points)), np.empty_like(points)
    for i, point in enumerate(points):
        indices = center_tree.query_ball_point(point, float(upper[i]+maximum_radius+1e-9), eps=0) if accelerated else np.arange(len(triangles))
        candidates = closest_points_on_triangles(point, triangles[indices])
        squared = np.sum((candidates-point)**2, axis=1)
        selected = np.argmin(squared)
        closest[i], distances[i] = candidates[selected], np.sqrt(squared[selected])
    return distances, closest


def calculate_depth(mask, affine, factor=4):
    """Depth at ORIGINAL voxel centers, relative to a tricubic signed-EDT surface.

    mask is binary membership, not numeric atlas IDs. All False entries count
    as outside, including label 0. Outside the image is unknown: no padding.
    EDT requires orthogonal physical axes; rotated/flipped/anisotropic axes work.
    Sheared affines are rejected rather than silently computing a wrong metric.
    """
    mask = np.asarray(mask)
    if mask.ndim != 3 or min(mask.shape) < 2 or mask.dtype.kind not in "buif" or not np.isfinite(mask).all() or not np.isin(mask, [0, 1]).all():
        raise ValueError("mask must be a finite binary 3D array with axes >= 2")
    mask = mask.astype(bool)
    if not mask.any() or mask.all():
        raise ValueError("Both inside and outside voxels are required")
    affine, _ = _affine_matrix(affine)
    factor = _positive_integer(factor, "factor")
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    axes = affine[:3, :3]/spacing
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6, rtol=0):
        raise ValueError("Signed EDT requires orthogonal axes; sheared affine is not supported")
    inside = distance_transform_edt(mask, sampling=spacing)
    outside = distance_transform_edt(~mask, sampling=spacing)
    signed = inside-outside
    coordinates = np.argwhere(mask)
    coordinates = coordinates[np.lexsort((coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]))]
    # Two-source-voxel halo contains the local Catmull-Rom interpolation support
    # for cells straddling the label boundary. Compute EDT BEFORE cropping.
    lower = np.maximum(0, coordinates.min(axis=0)-2)
    upper = np.minimum(mask.shape, coordinates.max(axis=0)+3)
    roi = signed[tuple(slice(int(a), int(b)) for a, b in zip(lower, upper))]
    roi_affine = affine.copy()
    roi_affine[:3, 3] = nib.affines.apply_affine(affine, lower)
    dense, dense_affine = resample_tricubic(roi, roi_affine, factor)
    vertices, faces = zero_surface(dense, dense_affine)
    world = nib.affines.apply_affine(affine, coordinates)
    depth, nearest = surface_distances(world, vertices, faces)
    depth_map = np.full(mask.shape, np.nan, dtype=np.float32)
    depth_map[tuple(coordinates.T)] = depth
    touch = any(mask.take(edge, axis=axis).any() for axis in range(3) for edge in (0, -1))
    metadata = dict(method="signed EDT -> Catmull-Rom tricubic -> zero surface via marching tetrahedra -> point-to-triangle distance",
                    unit="mm", interpolation_factor=factor, dense_spacing_mm=(spacing/factor).tolist(),
                    source_spacing_mm=spacing.tolist(), isosurface_level=0,
                    signed_field="EDT(mask) - EDT(not mask); positive inside",
                    region_outside="every different label including 0", image_outside="unknown; no padding or caps",
                    region_touches_image_boundary=bool(touch), original_voxels=len(coordinates),
                    surface_vertices=len(vertices), surface_triangles=len(faces),
                    min_mm=float(depth.min()), median_mm=float(np.median(depth)), max_mm=float(depth.max()),
                    accuracy="exact distance to reconstructed mesh; mesh approximates tricubic zero surface; atlas resolution still limits anatomy",
                    voxel_order="k, then j, then i; zero-based coordinates", roi_lower_ijk0=lower.tolist(), roi_shape=list(roi.shape))
    return dict(depth_mm=depth, coordinates_ijk0=coordinates, coordinates_mm=world, nearest_surface_mm=nearest,
                outside_center_distance_mm=inside[tuple(coordinates.T)], depth_map=depth_map,
                vertices_mm=vertices, faces=faces, affine=affine, metadata=metadata)


def plot_depth(output_file, result, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    depth = result["depth_map"]
    affine = result["affine"]
    coordinates = result["coordinates_ijk0"]
    center = coordinates[np.argmin(np.sum((coordinates - coordinates.mean(axis=0))**2, axis=1))]
    spacings = nib.affines.voxel_sizes(affine)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for axis, (ax, name) in enumerate(zip(axes, ("Sagittal", "Coronal", "Axial"))):
        keep = [i for i in range(3) if i != axis]
        plane = np.take(depth, center[axis], axis=axis)
        image = ax.imshow(plane.T, origin="lower", cmap="viridis", vmin=0,
                          vmax=result["depth_mm"].max(), aspect=spacings[keep[1]] / spacings[keep[0]])
        ax.set_title(name)
        ax.set_axis_off()
    fig.colorbar(image, ax=axes, label="Depth (mm)", shrink=0.8)
    fig.suptitle(f"Label {label} — distance to reconstructed surface")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", "--label", type=int, nargs="+", required=True)
    parser.add_argument("--atlas", type=Path, default=PROJECT_DIR.parent / "JHU_ICMB_labels" / "JHU-ICBM-labels-2mm.nii.gz")
    parser.add_argument("--factor", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs" / "voxel_depth")
    args = parser.parse_args()
    atlas = nib.load(args.atlas)
    data = atlas.get_fdata()
    if not np.isfinite(data).all() or not np.equal(data, np.rint(data)).all():
        parser.error("Atlas must contain finite integer label IDs")
    if len(set(args.labels)) != len(args.labels) or any(label <= 0 or not (data == label).any() for label in args.labels):
        parser.error("Choose unique positive label IDs present in the atlas")
    for label in args.labels:
        result = calculate_depth(data == label, atlas.affine, args.factor)
        plot_depth(args.output_dir / f"label_{label}_depth.jpg", result, label)


if __name__ == "__main__":
    main()
