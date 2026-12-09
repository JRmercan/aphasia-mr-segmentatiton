"""Time the full coursework preprocessing sequence in Python."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from monai.transforms import Compose, CropForegroundd, EnsureTyped, LoadImaged, NormalizeIntensityd, Spacingd

from benchmark_python import DIRECTORY, normalize, read_pair


ENGINE = DIRECTORY / "arc_preprocess_engine.py"
TEMPLATE_DIR = DIRECTORY.parent / "mni152_2009a_sym"
TEMPLATE_STEM = "tpl-MNI152NLin2009aSym_res-1_"
TEMPLATE = TEMPLATE_DIR / (TEMPLATE_STEM + "T1w.nii.gz")
BRAIN = TEMPLATE_DIR / (TEMPLATE_STEM + "desc-brain_mask.nii.gz")


def render(image, mask, path):
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.6), facecolor="#f4f7fb")
    for ax, (dim, label) in zip(axes, ((2, "Aksiyal"), (1, "Koronal"), (0, "Sagital"))):
        index = int(np.argmax(mask.sum(axis=tuple(a for a in range(3) if a != dim))))
        gray, overlay = (np.take(item, index, axis=dim).T for item in (image, mask))
        ax.imshow(gray, cmap="gray", origin="lower", vmin=-2, vmax=2)
        ax.contour(overlay, [.5], colors=["#f9ac3c"], linewidths=1)
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    figure.suptitle("Python / MONAI  ·  sub-M2012  ·  MNI152", fontsize=13, weight="bold")
    figure.savefig(path, dpi=130, facecolor=figure.get_facecolor())
    plt.close(figure)


def engine(stage, *inputs):
    subprocess.run([sys.executable, str(ENGINE), stage, *(str(arg) for arg in inputs)], check=True)


def benchmark(rep):
    output = DIRECTORY / "full_benchmark" / "python" / f"run_{rep}"
    output.mkdir(parents=True, exist_ok=True)
    cropped = Compose([
        LoadImaged(("image", "label"), ensure_channel_first=True),
        Spacingd(("image", "label"), pixdim=(1., 1., 1.), mode=("bilinear", "nearest")),
        CropForegroundd(("image", "label"), source_key="image", allow_smaller=True),
        NormalizeIntensityd("image", nonzero=True, channel_wise=True, dtype=np.float32),
        EnsureTyped(("image", "label")),
    ])
    started = perf_counter()
    initial, mask, spacing = read_pair()
    read_time = perf_counter()
    _, center, scale = normalize(initial)
    voxels = int(np.count_nonzero(mask))
    volume = voxels * float(np.prod(spacing, dtype=np.float64)) / 1000
    normalize_time = perf_counter()
    engine("n4", DIRECTORY / "T1w.nii", output / "T1_N4.nii")
    n4_time = perf_counter()
    engine("syn", output / "T1_N4.nii", DIRECTORY / "lesion_in_T1.nii", TEMPLATE, BRAIN, output)
    syn_time = perf_counter()
    print(f"Python run {rep}: SyN finished in {syn_time - n4_time:.1f} s", flush=True)
    row = cropped({"image": str(output / "T1_MNI.nii"), "label": str(output / "mask_MNI.nii")})
    image, lesion = (row[key][0].cpu().numpy() for key in ("image", "label"))
    if image.shape != lesion.shape or not np.array_equal(np.unique(lesion), [0, 1]):
        raise ValueError("MONAI produced invalid image/mask crops")
    crop_time = perf_counter()
    render(image, lesion, output / "three_planes.png")
    render_time = perf_counter()
    times = np.diff([started, read_time, normalize_time, n4_time, syn_time, crop_time, render_time])
    stats = {
        "route": "Python", "replicate": rep, "volume_native_ml": volume,
        "native_voxels": voxels, "native_mean": float(center), "native_sd": float(scale),
        "crop_shape_xyz": list(image.shape), "crop_voxels": int(np.count_nonzero(lesion)),
        "crop_start_xyz": row["foreground_start_coord"].tolist(),
        "stage_seconds": times.tolist(),
    }
    (output / "timings.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("replicate", type=int)
    torch.set_num_threads(2)
    benchmark(parser.parse_args().replicate)
