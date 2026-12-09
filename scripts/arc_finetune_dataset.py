"""Build the ARC development dataset in the frozen ATLAS model space."""

from project_paths import NNUNET_ROOT

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import SimpleITK as sitk

from arc_align_all import write_json
from arc_align_pilot import same_grid
from arc_atlas_baseline_prep import ARC_T1, BASE as BASELINE, load_template, preprocess
from evaluate_atlas_hd95 import RESULTS as ATLAS


NNUNET = Path(str(NNUNET_ROOT))
DATASET_NAME = "Dataset502_ARC"
RAW_DATASET = NNUNET / "raw" / DATASET_NAME
PREPROCESSED = NNUNET / "preprocessed" / DATASET_NAME
PLANS_NAME = "nnUNetPlansATLAS"
CONFIGURATION = "3d_fullres"
SPLIT_PATH = ARC_T1 / "split_v1.json"


def load_split():
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    groups = {key: set(split[key]) for key in ("train", "validation", "test")}
    joined = set.union(*groups.values())
    if [len(group) for group in groups.values()] != [141, 31, 31] or len(joined) != 203:
        raise ValueError("Invalid or overlapping ARC patient IDs")
    return split, groups


def process_case(case):
    registration = preprocess(case, RAW_DATASET)
    subject = case["subject"]
    output = RAW_DATASET / "labelsTr" / f"{subject}.nii.gz"
    qc_path = RAW_DATASET / "arc_registrations" / subject / "label_qc.json"
    transform_path = qc_path.with_name("MNI_to_native_sampling.tfm")
    if output.is_file() and qc_path.is_file() and qc_path.stat().st_mtime_ns >= transform_path.stat().st_mtime_ns:
        return registration, json.loads(qc_path.read_text(encoding="utf-8"))
    reference, _, _ = load_template()
    native = sitk.ReadImage(str(ARC_T1 / case["aligned_mask_path"]), sitk.sitkUInt8)
    matrix = sitk.ReadTransform(str(transform_path))
    warped = sitk.Resample(native, reference, matrix, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    restored = sitk.Resample(warped, native, matrix.GetInverse(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    a, b = (sitk.GetArrayViewFromImage(image) > 0 for image in (native, restored))
    n_mni = int(np.count_nonzero(sitk.GetArrayViewFromImage(warped)))
    n_native = int(np.count_nonzero(a))
    if not n_mni or not n_native or not same_grid(reference, warped):
        raise ValueError(f"{subject}: a lesion mask is empty or on a different grid")
    dice = 2 * np.count_nonzero(a & b) / (n_native + np.count_nonzero(b))
    expected = n_native * math.prod(native.GetSpacing()) / registration["determinant"]
    qc = {
        "native_label_voxels": n_native, "mni_label_voxels": n_mni,
        "native_roundtrip_dice": float(dice), "relative_mni_volume_error": float(n_mni / expected - 1),
    }
    temporary = output.with_name(f".{subject}.inprogress.nii.gz")
    sitk.WriteImage(warped, str(temporary))
    temporary.replace(output)
    write_json(qc_path, qc)
    return registration, qc


def freeze(path, value):
    if path.is_file() and json.loads(path.read_text(encoding="utf-8")) != value:
        raise ValueError(f"Existing ARC experiment data differs: {path}")
    write_json(path, value)


def main():
    started = perf_counter()
    split, groups = load_split()
    manifest = json.loads((ARC_T1 / "alignment_qc.json").read_text(encoding="utf-8"))
    subset = groups["train"] | groups["validation"]
    cases = sorted((case for case in manifest["cases"] if case["subject"] in subset), key=lambda case: case["subject"])
    if manifest["failures"] or {case["subject"] for case in cases} != subset or len(cases) != len(subset):
        raise ValueError("Alignment manifest does not cover the ARC development group")
    for path in (RAW_DATASET / "imagesTr", RAW_DATASET / "labelsTr", PREPROCESSED):
        path.mkdir(parents=True, exist_ok=True)

    print(f"Preparing {len(cases)} ARC T1 images/labels in the ATLAS grid", flush=True)
    results, errors = [], []
    with ProcessPoolExecutor(max_workers=4) as executor:
        pending = {executor.submit(process_case, case): case["subject"] for case in cases}
        for index, future in enumerate(as_completed(pending), 1):
            subject = pending[future]
            try:
                registration, mask = future.result()
                flags = list(registration["flags"])
                if mask["native_roundtrip_dice"] < .96 or abs(mask["relative_mni_volume_error"]) > .05:
                    flags.append("review_resampled_label")
                results.append({"subject": subject, "flags": flags, "registration": registration, "label_qc": mask})
            except Exception as exc:
                errors.append(subject)
                print(f"ERROR {subject}: {exc}", flush=True)
                continue
            if flags:
                print(f"REVIEW {subject}: {flags}", flush=True)
            if index % 10 == 0 or index == len(cases):
                print(f"{index}/{len(cases)} | aligned {len(results)} | elapsed {perf_counter()-started:.0f}s", flush=True)
    if errors:
        raise SystemExit(f"Some ARC registrations failed: {errors}; finished pairs are saved")

    results.sort(key=lambda row: row["subject"])
    for subdir, suffix in (("imagesTr", "_0000.nii.gz"), ("labelsTr", ".nii.gz")):
        ids = {path.name.removesuffix(suffix) for path in (RAW_DATASET / subdir).glob(f"sub-*{suffix}")}
        if ids != subset:
            raise ValueError(f"Missing or unexpected patients in {subdir}")
    dataset_json = json.loads((ATLAS / "dataset.json").read_text(encoding="utf-8"))
    dataset_json["numTraining"] = len(subset)
    freeze(RAW_DATASET / "dataset.json", dataset_json)
    freeze(PREPROCESSED / "splits_final.json", [{"train": split["train"], "val": split["validation"]}])
    plans = json.loads((ATLAS / "plans.json").read_text(encoding="utf-8"))
    plans["dataset_name"] = DATASET_NAME
    plans["plans_name"] = PLANS_NAME
    freeze(PREPROCESSED / f"{PLANS_NAME}.json", plans)
    write_json(RAW_DATASET / "arc_mni_qc.json", results)
    print(f"Dataset ready at {RAW_DATASET}; review {sum(bool(row['flags']) for row in results)} cases", flush=True)


if __name__ == "__main__":
    main()
