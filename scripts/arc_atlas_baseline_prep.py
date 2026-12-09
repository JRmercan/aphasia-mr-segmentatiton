"""Prepare ARC T1 intensities on the grid used for ATLAS model training."""

from project_paths import NNUNET_ROOT

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import SimpleITK as sitk
from threadpoolctl import threadpool_limits

from arc_align_all import OUTPUT as ARC_T1, RAW, write_json
from arc_align_pilot import PROJECT, same_grid
from arc_mni_affine import register_correlation


BASE = PROJECT / "data" / "processed" / "ARC_ATLAS_Baseline_v1"
TEMPLATE_DIRECTORY = Path(__file__).with_name("mni152_2009a_sym")
TEMPLATE_NAME = "tpl-MNI152NLin2009aSym_res-1_"
ATLAS_REFERENCE = Path(str(NNUNET_ROOT / "raw" / "Dataset501_ATLAS" / "imagesTr" / "atlas_0001_0000.nii.gz"))
PREP_METHOD = "N4 then brain-masked multiscale correlation: rigid and affine (linear)"


def load_test_cases():
    manifest = json.loads((ARC_T1 / "alignment_qc.json").read_text(encoding="utf-8"))
    split = json.loads((ARC_T1 / "split_v1.json").read_text(encoding="utf-8"))
    wanted = set(split["test"])
    cases = {case["subject"]: case for case in manifest["cases"] if case["subject"] in wanted}
    if len(cases) != 31 or set(cases) != wanted or wanted.intersection(split["train"] + split["validation"]):
        raise ValueError("Expected the 31 unique ARC test participants")
    return [cases[subject] for subject in sorted(wanted)]


@lru_cache(maxsize=1)
def load_template():
    reference = sitk.ReadImage(str(TEMPLATE_DIRECTORY / (TEMPLATE_NAME + "T1w.nii.gz")), sitk.sitkFloat32)
    brain = sitk.ReadImage(str(TEMPLATE_DIRECTORY / (TEMPLATE_NAME + "desc-brain_mask.nii.gz")), sitk.sitkUInt8)
    if not (same_grid(reference, brain) and same_grid(reference, sitk.ReadImage(str(ATLAS_REFERENCE)))):
        raise ValueError("Template, template brain mask and ATLAS training grid must agree")
    dilated = sitk.BinaryDilate(brain, [4, 4, 4])
    return reference, brain, dilated


def n4_correct(image):
    reduced = sitk.Shrink(image, [3, 3, 3])
    tissue = sitk.OtsuThreshold(reduced, 0, 1, 128)
    correction = sitk.N4BiasFieldCorrectionImageFilter()
    correction.SetMaximumNumberOfIterations([35, 25, 15])
    correction.Execute(reduced, tissue)
    field = sitk.Cast(sitk.Exp(correction.GetLogBiasFieldAsImage(image)), sitk.sitkFloat32)
    return sitk.Cast(image / field, sitk.sitkFloat32)


def registration_metrics(fixed, brain, moving, transform):
    reduced_values = sitk.GetArrayViewFromImage(fixed)[::3, ::3, ::3]
    inside = sitk.GetArrayViewFromImage(brain)[::3, ::3, ::3] > 0
    sampled = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    moving_values = sitk.GetArrayViewFromImage(sampled)[::3, ::3, ::3][inside]
    valid = moving_values > 0
    shared = float(np.mean(valid))
    x, y = reduced_values[inside][valid], moving_values[valid]
    edges = (np.percentile(x, [1, 99]), np.percentile(y, [1, 99]))
    histogram, _, _ = np.histogram2d(np.clip(x, *edges[0]), np.clip(y, *edges[1]), bins=48, range=edges)
    joint = histogram / histogram.sum()
    independent = joint.sum(axis=0, keepdims=True) * joint.sum(axis=1, keepdims=True)
    positive = joint > 0
    return float(np.sum(joint[positive] * np.log(joint[positive] / independent[positive]))), shared


def screen(mi, coverage, scales):
    flags = []
    if mi < .08 or coverage < .95:
        flags.append("review_registration")
    if min(scales) < .75 or max(scales) > 1.25:
        flags.append("review_scaling")
    return flags


def right_hemisphere(template_brain, minimum_z=None):
    array = sitk.GetArrayFromImage(template_brain)
    center_x = template_brain.TransformPhysicalPointToIndex((0., 0., 0.))[0]
    array[:, :, :center_x - 3] = 0
    if minimum_z is not None:
        start_z = template_brain.TransformPhysicalPointToIndex((0., 0., minimum_z))[2]
        array[:start_z + 1] = 0
    result = sitk.GetImageFromArray(array)
    result.CopyInformation(template_brain)
    return result


def preprocess(case, dataset=None):
    start = perf_counter()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    subject = case["subject"]
    images = BASE / "images" if dataset is None else dataset / "imagesTr"
    registrations = BASE / "registrations" if dataset is None else dataset / "arc_registrations"
    image_path = images / f"{subject}_0000.nii.gz"
    registration_dir = registrations / subject
    transform_path = registration_dir / "MNI_to_native_sampling.tfm"
    metadata_path = registration_dir / "prep.json"
    if all(path.is_file() for path in (image_path, transform_path, metadata_path)):
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing.get("method") == PREP_METHOD and (
            "review_registration" not in existing["flags"] or existing.get("constrained_center_checked")
        ):
            flags = screen(existing["affine_mi"], existing["affine_coverage"], existing["singular_values"])
            if flags != existing["flags"]:
                existing["flags"] = flags
                write_json(metadata_path, existing)
            return existing

    fixed, brain, _ = load_template()
    native = sitk.ReadImage(str(RAW / case["t1_arc_path"]), sitk.sitkFloat32)
    corrected = n4_correct(native)
    with threadpool_limits(1):
        affine = register_correlation(fixed, brain, corrected)
        affine_mi, affine_coverage = registration_metrics(fixed, brain, corrected, affine)
        region = "whole brain"
        if affine_mi < .08 or affine_coverage < .95:
            right_brain = right_hemisphere(brain)
            retry = register_correlation(fixed, right_brain, corrected, whole_brain=brain)
            retry_mi, retry_coverage = registration_metrics(fixed, brain, corrected, retry)
            if retry_mi >= affine_mi and retry_coverage >= min(affine_coverage, .95):
                affine, affine_mi, affine_coverage = retry, retry_mi, retry_coverage
                region = "right hemisphere retry"
        superior_region_checked = affine_mi < .08 or affine_coverage < .95
        if superior_region_checked:
            upper_right = right_hemisphere(brain, minimum_z=-21.)
            retry = register_correlation(fixed, upper_right, corrected, whole_brain=brain)
            retry_mi, retry_coverage = registration_metrics(fixed, brain, corrected, retry)
            if retry_mi >= affine_mi and retry_coverage >= min(affine_coverage, .95):
                affine, affine_mi, affine_coverage = retry, retry_mi, retry_coverage
                region = "right superior region retry"
        constrained_center_checked = affine_mi < .08 or affine_coverage < .95
        if constrained_center_checked:
            for candidate_region, candidate_mask in (("whole brain", brain), ("right hemisphere", right_hemisphere(brain))):
                retry = register_correlation(
                    fixed, candidate_mask, corrected, whole_brain=brain, constrained_center=True,
                )
                retry_mi, retry_coverage = registration_metrics(fixed, brain, corrected, retry)
                if retry_mi >= affine_mi and retry_coverage >= min(affine_coverage, .95):
                    affine, affine_mi, affine_coverage = retry, retry_mi, retry_coverage
                    region = f"{candidate_region} constrained-center retry"
    matrix = np.asarray(affine.GetMatrix()).reshape(3, 3)
    determinant = float(np.linalg.det(matrix))
    if determinant <= 0:
        raise ValueError(f"{subject}: the affine flipped the image or is not invertible")

    registered = sitk.Resample(corrected, fixed, affine, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    if not same_grid(fixed, registered):
        raise ValueError(f"{subject}: ARC output does not match the ATLAS grid")
    scales = np.linalg.svd(matrix, compute_uv=False)
    flags = screen(affine_mi, affine_coverage, scales)

    registration_dir.mkdir(parents=True, exist_ok=True)
    temporary = image_path.with_name(f".{subject}_0000.inprogress.nii.gz")
    sitk.WriteImage(registered, str(temporary))
    temporary.replace(image_path)
    sitk.WriteTransform(affine, str(transform_path))
    result = {
        "subject": subject, "session": case["session"], "affine_mi": affine_mi,
        "affine_coverage": affine_coverage, "determinant": determinant,
        "singular_values": scales.tolist(), "flags": flags, "method": PREP_METHOD,
        "registration_region": region,
        "superior_region_checked": superior_region_checked,
        "constrained_center_checked": constrained_center_checked,
        "seconds": perf_counter() - start,
    }
    write_json(metadata_path, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    cases = load_test_cases()
    if args.pilot:
        cases = [cases[index] for index in (0, 15, 30)]
    (BASE / "images").mkdir(parents=True, exist_ok=True)
    failures = []
    with ProcessPoolExecutor(max_workers=3) as executor:
        pending = {executor.submit(preprocess, case): case["subject"] for case in cases}
        for index, task in enumerate(as_completed(pending), 1):
            try:
                case = task.result()
                print(f"{index}/{len(cases)} {case['subject']} "
                      f"MI {case['affine_mi']:.3f} "
                      f"coverage {case['affine_coverage']:.3f} flags {case['flags']} "
                      f"({case['seconds']:.1f}s)", flush=True)
            except Exception as error:
                failures.append(pending[task])
                print(f"ERROR {pending[task]}: {error}", flush=True)
    if failures:
        raise SystemExit(f"MNI preparation failed for {failures}")


if __name__ == "__main__":
    main()
