"""Verify output equivalence and render the measured MATLAB/Python comparison."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[1] / "outputs" / "matlab_python_on_isleme.png"
OPERATIONS = ("NIfTI okuma", "Z-score normalizasyonu", "Lezyon hacmi hesabı")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measurements():
    reports = {name: json.loads((HERE / f"{name.lower()}_measurements.json").read_text())
               for name in ("MATLAB", "Python")}
    matlab, python = reports["MATLAB"], reports["Python"]
    assert matlab["voxel_count"] == python["voxel_count"] == 64111
    assert tuple(matlab["shape"]) == tuple(python["shape"])
    assert np.isclose(matlab["volume_ml"], python["volume_ml"], rtol=0, atol=1e-9)
    assert np.isclose(matlab["intensity_mean"], python["intensity_mean"], rtol=1e-12)
    assert np.isclose(matlab["intensity_sd"], python["intensity_sd"], rtol=1e-12)
    a = loadmat(HERE / "matlab_normalized.mat", variable_names=["normalized"])["normalized"]
    b = np.load(HERE / "python_normalized.npy", mmap_mode="r", allow_pickle=False)
    assert a.shape == b.shape
    max_difference = float(np.max(np.abs(a - b)))
    assert max_difference < 1e-10
    summary = {"sample": "sub-M2012", "volume_ml": matlab["volume_ml"],
               "lesion_voxels": matlab["voxel_count"], "shape": matlab["shape"],
               "largest_absolute_normalization_difference": max_difference,
               "input_sha256": {name: digest(HERE / name) for name in ("T1w.nii", "lesion_in_T1.nii")}}
    for name, report in reports.items():
        times = np.asarray(report["timings_ms"])
        assert times.shape == (9, 3) and np.isfinite(times).all() and (times > 0).all()
        summary[name] = {
            "version": report["version"], "reader": report["reader"],
            "median_ms": dict(zip(OPERATIONS, np.median(times, axis=0).tolist())),
            "median_end_to_end_ms": float(np.median(times.sum(axis=1))),
            "min_ms": dict(zip(OPERATIONS, times.min(axis=0).tolist())),
            "max_ms": dict(zip(OPERATIONS, times.max(axis=0).tolist())),
        }
    (HERE / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    return summary


def render(result):
    ink, muted = "#17253c", "#506481"
    fig, ax = plt.subplots(figsize=(8.7, 5.1), facecolor="#f4f7fb")
    fig.subplots_adjust(left=.32, right=.92, top=.70, bottom=.24)
    fig.text(.085, .944, "MATLAB ve Python ön işleme süreleri", fontsize=18, weight="bold", va="top", color=ink)
    fig.text(.085, .860, "sub-M2012   ·   9 ölçümün ortancası   ·   1 CPU iş parçacığı", fontsize=10, color=muted)
    y = np.arange(len(OPERATIONS))
    for index, name, color in ((-.17, "MATLAB", "#077691"), (.17, "Python", "#6446a0")):
        values = list(result[name]["median_ms"].values())
        bars = ax.barh(y + index, values, height=.29, color=color, label=name)
        ax.bar_label(bars, labels=[f"{t:.2f}".replace(".", ",") for t in values],
                     padding=4, fontsize=8.8, color=ink)
    ax.set_yticks(y, OPERATIONS)
    ax.invert_yaxis()
    maximum = max(max(result[name]["median_ms"].values()) for name in ("MATLAB", "Python"))
    ax.set_xlim(0, 1.20 * maximum)
    ax.set_xlabel("Süre (ms)")
    ax.grid(axis="x", linewidth=.6, color="#e2e8f0")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, ncols=2)
    volume = f'{result["volume_ml"]:.3f}'.replace(".", ",")
    fig.text(.085, .089, f"Her iki araçta lezyon hacmi {volume} mL   ·   Başlangıç ve arşiv açma süreleri hariç",
             fontsize=8.8, color=muted)
    fig.text(.085, .051, f'NIfTI okuyucuları   MATLAB {result["MATLAB"]["reader"]}   ·   Python {result["Python"]["reader"]}',
             fontsize=8.5, color=muted)
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    results = measurements()
    render(results)
    print(json.dumps(results, indent=2, ensure_ascii=False))
