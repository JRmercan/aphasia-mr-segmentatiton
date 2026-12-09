"""Align ARC expert labels to their native T1s and record screening measurements."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
import os
from time import perf_counter

import numpy as np
import SimpleITK as sitk

from arc_align_pilot import PROJECT, RAW, one_file, paired_mi, rigid_registration, same_grid


OUTPUT = PROJECT / "data" / "processed" / "ARC_T1"
WORKERS = 4
THREADS_PER_WORKER = 2
QC_LIMITS = {
    "max_absolute_volume_change_percent": 5,
    "min_mask_roundtrip_dice": 0.98,
    "max_center_displacement_mm": 25,
    "max_rotation_deg": 15,
}


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_inputs(source):
    subject, session = source.parents[2].name, source.parents[1].name
    anatomy = RAW / subject / session / "anat"
    t1_path = one_file(anatomy, "*_T1w.nii.gz")
    t2_path = anatomy / source.name.replace("_desc-lesion_mask.nii.gz", ".nii.gz")
    fixed = sitk.ReadImage(str(t1_path), sitk.sitkFloat32)
    moving = sitk.ReadImage(str(t2_path), sitk.sitkFloat32)
    original = sitk.ReadImage(str(source))
    if not same_grid(moving, original):
        raise ValueError("T2 and its source mask grids differ")
    return (t1_path, t2_path), fixed, moving, sitk.Cast(original > 0, sitk.sitkUInt8)


def mask_measurements(fixed, original, mask, transform):
    restored = sitk.Resample(
        mask, original, transform.GetInverse(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8,
    )
    source = sitk.GetArrayViewFromImage(original)
    restored_array = sitk.GetArrayViewFromImage(restored)
    source_count = int(np.count_nonzero(source))
    mask_count = int(np.count_nonzero(sitk.GetArrayViewFromImage(mask)))
    restored_count = int(np.count_nonzero(restored_array))
    if not source_count or not mask_count:
        raise ValueError("Source or aligned mask is empty")
    before = source_count * math.prod(original.GetSpacing()) / 1000
    after = mask_count * math.prod(fixed.GetSpacing()) / 1000
    common_count = np.count_nonzero(np.bitwise_and(source, restored_array))
    return {
        "original_volume_ml": before,
        "aligned_volume_ml": after,
        "volume_change_percent": 100 * (after / before - 1),
        "mask_roundtrip_dice": float(2 * common_count / (source_count + restored_count)),
    }


def image_measurements(fixed, moving, transform):
    baseline = sitk.Resample(
        moving, fixed, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0.0, sitk.sitkFloat32,
    )
    aligned = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    try:
        before, after = paired_mi(fixed, baseline, aligned)
    except ValueError:
        before, after = None, None
    center = np.asarray(fixed.TransformContinuousIndexToPhysicalPoint(
        tuple((dim - 1) / 2 for dim in fixed.GetSize()),
    ))
    displacement = float(np.linalg.norm(np.asarray(transform.TransformPoint(center)) - center))
    rotation = np.asarray(transform.GetBackTransform().GetMatrix()).reshape(3, 3)
    angle = math.degrees(math.acos(float(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))
    return {
        "mi_before": before, "mi_after": after,
        "mi_change": after - before if after is not None else None,
        "center_displacement_mm": displacement, "rotation_deg": angle,
    }


def flags_for(result):
    flags = []
    if result["mi_change"] is None:
        flags.append("similarity_unavailable")
    elif result["mi_change"] < 0:
        flags.append("similarity_decreased")
    if abs(result["volume_change_percent"]) > QC_LIMITS["max_absolute_volume_change_percent"]:
        flags.append("volume_change")
    if result["mask_roundtrip_dice"] < QC_LIMITS["min_mask_roundtrip_dice"]:
        flags.append("roundtrip_overlap")
    if result["center_displacement_mm"] > QC_LIMITS["max_center_displacement_mm"]:
        flags.append("large_displacement")
    if result["rotation_deg"] > QC_LIMITS["max_rotation_deg"]:
        flags.append("large_rotation")
    return flags


def process_case(source):
    started = perf_counter()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(THREADS_PER_WORKER)
    subject, session = source.parents[2].name, source.parents[1].name
    out = OUTPUT / subject / session
    mask_path = out / "lesion_in_T1.nii.gz"
    transform_path = out / "T1_to_T2_sampling.tfm"
    metadata_path = out / "qc_metrics.json"
    if metadata_path.is_file() and mask_path.is_file() and transform_path.is_file():
        return json.loads(metadata_path.read_text(encoding="utf-8"))

    (t1_path, t2_path), fixed, moving, original = read_inputs(source)
    transform, stop = rigid_registration(fixed, moving)
    mask = sitk.Resample(original, fixed, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    result = {
        "subject": subject, "session": session,
        "t1_arc_path": t1_path.relative_to(RAW).as_posix(),
        "t2_arc_path": t2_path.relative_to(RAW).as_posix(),
        "source_mask_arc_path": source.relative_to(RAW).as_posix(),
        "aligned_mask_path": mask_path.relative_to(OUTPUT).as_posix(),
        "transform_path": transform_path.relative_to(OUTPUT).as_posix(),
        **mask_measurements(fixed, original, mask, transform),
        **image_measurements(fixed, moving, transform),
        "optimizer_stop": stop,
    }
    result["flags"] = flags_for(result)

    out.mkdir(parents=True, exist_ok=True)
    temporary_mask = out / ".lesion_in_T1.inprogress.nii.gz"
    temporary_transform = out / ".T1_to_T2_sampling.inprogress.tfm"
    sitk.WriteImage(mask, str(temporary_mask))
    sitk.WriteTransform(transform, str(temporary_transform))
    saved = sitk.ReadImage(str(temporary_mask))
    if not same_grid(fixed, saved) or not np.array_equal(np.unique(sitk.GetArrayViewFromImage(saved)), [0, 1]):
        raise ValueError("Saved mask is not binary or does not match target T1 grid")
    temporary_mask.replace(mask_path)
    temporary_transform.replace(transform_path)
    result["seconds"] = perf_counter() - started
    write_json(metadata_path, result)
    return result


def write_manifests(results, failures):
    results.sort(key=lambda row: (row["subject"], row["session"]))
    write_json(OUTPUT / "alignment_qc.json", {
        "cases_expected": len(results) + len(failures),
        "cases_aligned": len(results),
        "qc_screening_limits": QC_LIMITS,
        "cases": results, "failures": failures,
    })
    fields = list(results[0])
    temporary = OUTPUT / "alignment_qc.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({**row, "flags": "|".join(row["flags"])} for row in results)
    temporary.replace(OUTPUT / "alignment_qc.csv")


def main():
    mask_root = RAW / "derivatives" / "lesion_masks"
    sources = sorted(mask_root.glob("sub-*/ses-*/anat/*_T2w_desc-lesion_mask.nii.gz"))
    if len(sources) != 203 or len({source.parents[2].name for source in sources}) != len(sources):
        raise ValueError(f"Expected masks for 203 distinct ARC participants; found {len(sources)} masks")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    results, failures = [], []
    start = perf_counter()
    print(f"Starting {len(sources)} ARC registrations with {WORKERS} workers", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        tasks = {executor.submit(process_case, source): source for source in sources}
        for index, future in enumerate(as_completed(tasks), 1):
            try:
                results.append(future.result())
            except Exception as error:
                source = tasks[future].relative_to(RAW).as_posix()
                failures.append({"source": source, "error": str(error)})
                print(f"ERROR {source}: {error}", flush=True)
            if index % 5 == 0 or index == len(sources):
                print(f"{index}/{len(sources)} | aligned {len(results)} | failed {len(failures)} | "
                      f"elapsed {perf_counter() - start:.0f}s", flush=True)
    if results:
        write_manifests(results, failures)
    if failures:
        raise SystemExit(f"{len(failures)} alignment(s) failed; successful cases were saved")
    print(f"Complete. {sum(bool(case['flags']) for case in results)} cases marked for review.", flush=True)


if __name__ == "__main__":
    main()
