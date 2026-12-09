"""Create diagnostic slice panels for alignment flags in the ARC batch."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk

from arc_align_all import OUTPUT
from arc_align_pilot import RAW, intensity_limits, slice_views, to_ras_array


def render(case, directory):
    t1 = sitk.ReadImage(str(RAW / case["t1_arc_path"]), sitk.sitkFloat32)
    t2 = sitk.ReadImage(str(RAW / case["t2_arc_path"]), sitk.sitkFloat32)
    mask = sitk.ReadImage(str(OUTPUT / case["aligned_mask_path"]), sitk.sitkUInt8)
    transform = sitk.ReadTransform(str(OUTPUT / case["transform_path"]))
    versions = [t1]
    for mapping in (sitk.Transform(3, sitk.sitkIdentity), transform):
        versions.append(sitk.Resample(t2, t1, mapping, sitk.sitkLinear, 0, sitk.sitkFloat32))
    volumes = [to_ras_array(image) for image in versions]
    label = to_ras_array(mask) > 0
    limits = [intensity_limits(volume) for volume in volumes]

    figure, axes = plt.subplots(3, 4, figsize=(8.8, 6.4), facecolor="#f5f7fb")
    figure.subplots_adjust(top=.84, bottom=.035, left=.08, right=.975, hspace=.11, wspace=.06)
    figure.text(.08, .961, f'{case["subject"]}  •  {case["session"]}', va="top",
                fontsize=14, weight="bold", color="#13213a")
    metrics = (
        f'Benzerlik {case["mi_before"]:.3f} → {case["mi_after"]:.3f}'
        f'  •  Merkezdeki düzeltme {case["center_displacement_mm"]:.1f} mm'
        f'  •  Hacim farkı %{case["volume_change_percent"]:+.2f}'
    )
    figure.text(.08, .909, metrics, va="top", fontsize=9, color="#40516d")
    for ax, title in zip(axes[0], ("Önce • T1 / T2", "Sonra • T1 / T2", "T1 ve maske", "Hizalanmış T2 ve maske")):
        box = ax.get_position()
        figure.text((box.x0 + box.x1) / 2, .855, title, ha="center", fontsize=8.5)

    for row, dimension, plane in zip(axes, (2, 1, 0), ("Aksiyal", "Koronal", "Sagital")):
        *selected, lesion = slice_views(volumes, label, dimension)
        gray = [np.clip((image - low) / (high - low), 0, 1)
                for image, (low, high) in zip(selected, limits)]
        y, x = np.indices(lesion.shape)
        checkerboard = (y // 15 + x // 15) % 2 == 0
        panels = [np.where(checkerboard, gray[0], gray[index]) for index in (1, 2)]
        for ax, panel in zip(row, (*panels, gray[0], gray[2])):
            ax.imshow(panel, cmap="gray", vmin=0, vmax=1, origin="lower")
            ax.axis("off")
        for ax in row[2:]:
            ax.contour(lesion, [0.5], colors=["#ff9e36"], linewidths=.85)
        box = row[0].get_position()
        figure.text(.04, (box.y0 + box.y1) / 2, plane, rotation=90,
                    ha="center", va="center", fontsize=8)

    figure.savefig(directory / f'{case["subject"]}_3_duzlem.jpg', dpi=115)
    plt.close(figure)


def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    cases = json.loads((OUTPUT / "alignment_qc.json").read_text(encoding="utf-8"))["cases"]
    flagged = [case for case in cases if case["flags"]]
    directory = OUTPUT / "review"
    directory.mkdir(exist_ok=True)
    for case in flagged:
        render(case, directory)
        print(case["subject"], ", ".join(case["flags"]), flush=True)


if __name__ == "__main__":
    main()
