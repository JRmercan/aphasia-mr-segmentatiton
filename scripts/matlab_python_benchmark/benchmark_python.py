"""Time the same NIfTI I/O and calculations as arc_matlab_benchmark.m."""

import json
from pathlib import Path
from platform import python_version
from time import perf_counter

import nibabel as nib
import numpy as np
from threadpoolctl import threadpool_limits


DIRECTORY = Path(__file__).resolve().parent


def read_pair():
    records = [nib.load(DIRECTORY / name, mmap=False) for name in ("T1w.nii", "lesion_in_T1.nii")]
    image, mask = (np.asarray(record.dataobj) for record in records)
    assert image.shape == mask.shape
    assert records[1].header.get_xyzt_units()[0] == "mm"
    return image, mask, records[1].header.get_zooms()[:3]


def normalize(raw):
    image = raw.astype(np.float64, copy=True)
    region = image > 0
    values = image[region]
    center, scale = np.mean(values), np.std(values, ddof=0)
    image[region] = (values - center) / scale
    return image, center, scale


def main():
    timings = []
    with threadpool_limits(1):
        for attempt in range(11):
            start = perf_counter()
            image, mask, spacing = read_pair()
            read_done = perf_counter()
            normalized, center, scale = normalize(image)
            normalize_done = perf_counter()
            voxels = int(np.count_nonzero(mask > 0))
            volume = voxels * float(np.prod(spacing, dtype=np.float64)) / 1000
            volume_done = perf_counter()
            if attempt >= 2:
                values = np.diff([start, read_done, normalize_done, volume_done])
                timings.append((values * 1000).tolist())
            del image, mask
            if attempt < 10:
                del normalized

    result = {
        "version": python_version(), "reader": f"NiBabel {nib.__version__}",
        "numpy": np.__version__, "timings_ms": timings, "shape": list(normalized.shape),
        "voxel_count": voxels, "volume_ml": volume, "intensity_mean": float(center), "intensity_sd": float(scale),
    }
    (DIRECTORY / "python_measurements.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.save(DIRECTORY / "python_normalized.npy", normalized, allow_pickle=False)
    print(f"Python: {voxels:,} lesion voxels, {volume:.3f} mL", flush=True)


if __name__ == "__main__":
    main()
