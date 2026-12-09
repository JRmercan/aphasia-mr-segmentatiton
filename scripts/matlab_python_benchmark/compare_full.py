"""Verify the matching two-language runs and produce report-ready figures."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from benchmark_full_python import BRAIN, TEMPLATE


HERE = Path(__file__).resolve().parent
RUNS = HERE / "full_benchmark"
OUT = HERE.parents[1] / "outputs"
STAGES = ("NIfTI okuma", "Z-score ve hacim", "N4 düzeltmesi", "MNI152 SyN ve maske aktarımı",
          "1 mm MNI verisi ve ön plan kırpma", "Üç düzlemde PNG oluşturma")


def read_mni(path):
    t1, mask = [nib.load(path / name) for name in ("T1_MNI.nii", "mask_MNI.nii")]
    template = nib.load(TEMPLATE)
    if any(volume.shape != template.shape or not np.allclose(volume.affine, template.affine, atol=1e-3)
           for volume in (t1, mask)):
        raise ValueError("The registered image and mask must share the 1 mm MNI template grid")
    image, label = (np.asanyarray(volume.dataobj) for volume in (t1, mask))
    if not np.isfinite(image).all() or not np.array_equal(np.unique(label), (0, 1)):
        raise ValueError("Nonfinite T1 or invalid and empty MNI lesion label")
    return image, label.astype(bool)


def draw_qc(path, target):
    image, mask = read_mni(path)
    baseline = np.asanyarray(nib.load(TEMPLATE).dataobj)
    brain = np.asanyarray(nib.load(BRAIN).dataobj) > 0
    volume_native = np.asanyarray(nib.load(HERE / "T1w.nii").dataobj)
    n4 = np.asanyarray(nib.load(path / "T1_N4.nii").dataobj)
    if volume_native.shape != n4.shape or np.ptp(n4 - volume_native) == 0:
        raise ValueError("N4 did not provide a spatially varying correction in native space")
    atlas_limits, alignment_limits = (np.percentile(val[brain], [2, 98]) for val in (baseline, image))
    figure, axes = plt.subplots(3, 3, figsize=(8.6, 8.8), facecolor="#f4f7fb")
    figure.subplots_adjust(left=.085, right=.94, top=.855, bottom=.07, hspace=.17, wspace=.075)
    figure.text(.085, .97, "MNI152 hizalama kalite kontrolü", fontsize=18, weight="bold",
                color="#17253c", va="top")
    figure.text(.085, .928, "sub-M2012  ·  N4 düzeltmesi ve ANTs SyN sonrasında", fontsize=10,
                color="#516581", va="top")
    columns = ("MNI152 şablonu", "Hizalanmış T1", "T1 ve uzman maskesi")
    for ax, title in zip(axes[0], columns):
        position = ax.get_position()
        figure.text((position.x0 + position.x1) / 2, .884, title, ha="center", fontsize=10)
    for row, dim, name in zip(axes, (2, 1, 0), ("Aksiyal", "Koronal", "Sagital")):
        index = int(np.argmax(mask.sum(axis=tuple(a for a in range(3) if a != dim))))
        for ax, volume, limits in zip(row, (baseline, image, image),
                                      (atlas_limits, alignment_limits, alignment_limits)):
            ax.imshow(np.take(volume, index, axis=dim).T, cmap="gray", origin="lower",
                      vmin=limits[0], vmax=limits[1])
            ax.axis("off")
        row[-1].contour(np.take(mask, index, axis=dim).T, [.5], colors=["#ffa52f"], linewidths=1)
        pos = row[0].get_position()
        figure.text(.043, (pos.y0 + pos.y1) / 2, name, fontsize=9, rotation=90, ha="center", va="center")
    figure.savefig(target, dpi=155)
    plt.close(figure)


def summarize(times):
    values = np.asarray(times)
    if values.ndim != 2 or values.shape[1] != len(STAGES) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Missing or invalid full pipeline timings")
    return {
        "median_seconds": dict(zip(STAGES, np.median(values, axis=0).tolist())),
        "median_total_seconds": float(np.median(values.sum(axis=1))),
        "replicate_seconds": values.tolist(),
    }


def compare(replicates):
    measurements = {"MATLAB": [], "Python": []}
    qc = []
    for rep in range(1, replicates + 1):
        matlab, python = (RUNS / route / f"run_{rep}" for route in ("matlab", "python"))
        a, b = (json.loads((path / "timings.json").read_text()) for path in (matlab, python))
        for name, row in zip(measurements, (a, b)):
            assert row["route"] == name and row["replicate"] == rep
            assert row["native_voxels"] == 64111 and np.isclose(row["volume_native_ml"], 64.111)
            measurements[name].append(row["stage_seconds"])
        assert a["crop_shape_xyz"] == b["crop_shape_xyz"] and a["crop_start_xyz"] == b["crop_start_xyz"]
        for op in ("native_mean", "native_sd"):
            assert np.isclose(a[op], b[op], rtol=1e-10)
        p, x = read_mni(matlab)
        q, y = read_mni(python)
        first, second = (np.asanyarray(nib.load(path / "T1_N4.nii").dataobj) for path in (matlab, python))
        label_dice = float(2 * np.count_nonzero(x & y) / (np.count_nonzero(x) + np.count_nonzero(y)))
        difference = float(np.max(np.abs(first - second)))
        assert difference < 1e-3 and label_dice >= .98
        assert np.count_nonzero(x) == a["crop_voxels"] and np.count_nonzero(y) == b["crop_voxels"]
        qc.append({
            "replicate": rep, "n4_max_abs_difference": difference,
            "mni_lesion_mask_dice_between_implementations": label_dice,
            "mni_image_max_abs_difference": float(np.max(np.abs(p - q))),
            "mni_lesion_voxels_matlab": int(x.sum()), "mni_lesion_voxels_python": int(y.sum()),
        })
    report = {"case": "sub-M2012", "replicates_per_route": replicates, "native_lesion_volume_ml": 64.111,
              "pipeline": {name: summarize(times) for name, times in measurements.items()}, "qc": qc}
    (RUNS / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def timing_figure(report, target):
    figure, ax = plt.subplots(figsize=(9.4, 6.2), facecolor="#f4f7fb")
    figure.subplots_adjust(left=.35, right=.91, top=.73, bottom=.23)
    figure.text(.075, .95, "MATLAB ve Python tam ön işleme süreleri",
                va="top", fontsize=17, weight="bold", color="#17253c")
    figure.text(.075, .866, f'sub-M2012  ·  {report["replicates_per_route"]} eşleştirilmiş tekrarın ortancası',
                fontsize=10, color="#516581")
    indexes = np.arange(len(STAGES))
    for name, offset, color in (("MATLAB", -.12, "#087b8b"), ("Python", .12, "#6d49aa")):
        durations = list(report["pipeline"][name]["median_seconds"].values())
        ax.scatter(durations, indexes + offset, color=color, label=name, s=35, zorder=3)
    ax.set_xscale("log")
    ax.set_yticks(indexes, STAGES)
    ax.invert_yaxis()
    ax.set_xlabel("Süre (saniye, log ölçek)")
    ax.grid(axis="x", linewidth=.55, alpha=.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, ncols=2, fontsize=9.5)
    figure.text(.075, .094, "N4 için SimpleITK, MNI152 için ANTs SyN motoru iki tarafta da aynı.",
                fontsize=8.9, color="#516581")
    figure.text(.075, .059, "Görselleştirme süresine PNG kaydı dahildir.", fontsize=8.9, color="#516581")
    figure.savefig(target, dpi=165)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=2)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.pilot:
        draw_qc(RUNS / "validation_pilot", RUNS / "pilot_qc.jpg")
        return
    report = compare(args.replicates)
    timing_figure(report, OUT / "matlab_python_tam_on_isleme.png")
    draw_qc(RUNS / "python" / "run_1", OUT / "matlab_python_mni_qc.png")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
