"""Save an axial MRI slice as a PNG."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from MRI_loader import MRIDATA
from voxel_histograms import PROJECT_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--slice", type=int, help="Zero-based slice index (default: middle slice)")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "outputs" / "mri_slice.jpg")
    args = parser.parse_args()
    if args.output.suffix.lower() not in (".jpg", ".jpeg"):
        parser.error("--output must be a .jpg or .jpeg file")

    data = MRIDATA(str(args.image))
    z = args.slice if args.slice is not None else data.shape[2] // 2
    if not 0 <= z < data.shape[2]:
        parser.error(f"--slice must be between 0 and {data.shape[2] - 1}")

    fig, ax = plt.subplots()
    image = ax.imshow(data[:, :, z + 1], cmap="gray")
    ax.set_axis_off()
    fig.colorbar(image, ax=ax)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
