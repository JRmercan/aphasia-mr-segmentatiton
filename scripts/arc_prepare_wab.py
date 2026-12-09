"""Match ARC expert masks with participant-level WAB-R AQ for regression."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from statistics import median

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from arc_atlas_baseline_prep import ARC_T1, BASE as BASELINE, PREP_METHOD, RAW, TEMPLATE_DIRECTORY, TEMPLATE_NAME
from arc_align_all import write_json
from arc_align_pilot import PROJECT, same_grid
from arc_finetune_dataset import RAW_DATASET, SPLIT_PATH, load_split


OUTPUT = PROJECT / "data" / "processed" / "ARC_WAB_AQ_v1"
CLINICAL_SOURCE = RAW / "participants.tsv"


def bounded_number(row, field, lower, upper):
    value = float(row[field])
    if not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f'{row["participant_id"]}: invalid {field}')
    return value


def read_clinical(patient_ids):
    selected = {}
    with CLINICAL_SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            subject = row["participant_id"]
            if subject not in patient_ids:
                continue
            if subject in selected:
                raise ValueError(f"Duplicate participant clinical record: {subject}")
            values = {
                "wab_aq": bounded_number(row, "wab_aq", 0, 100),
                "age_at_stroke": bounded_number(row, "age_at_stroke", 0, 120),
                "sex": row["sex"].strip(),
            }
            if not values["sex"] or values["sex"].lower() in {"n/a", "nan", "unknown"}:
                raise ValueError(f"{subject}: missing sex field")
            selected[subject] = values
    if set(selected) != patient_ids:
        raise ValueError("Clinical records are missing for one or more patients")
    return selected


def mask_for(case, group, template):
    subject = case["subject"]
    if group == "test":
        registration = BASELINE / "registrations" / subject
        path = OUTPUT / "test_expert_masks_MNI" / f"{subject}.nii.gz"
    else:
        registration = RAW_DATASET / "arc_registrations" / subject
        path = RAW_DATASET / "labelsTr" / f"{subject}.nii.gz"
    previous = json.loads((registration / "prep.json").read_text(encoding="utf-8"))
    if previous["subject"] != subject or previous["session"] != case["session"] or previous["method"] != PREP_METHOD:
        raise ValueError(f"{subject}: reference MNI registration differs from the ARC record")
    if group != "test":
        return path, sitk.ReadImage(str(path))

    source = sitk.ReadImage(str(ARC_T1 / case["aligned_mask_path"]), sitk.sitkUInt8)
    mapping = sitk.ReadTransform(str(registration / "MNI_to_native_sampling.tfm"))
    mask = sitk.Resample(source, template, mapping, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    restored = sitk.Resample(mask, source, mapping.GetInverse(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    before, after = (sitk.GetArrayViewFromImage(image) > 0 for image in (source, restored))
    common = np.count_nonzero(before & after)
    roundtrip = 2 * common / (np.count_nonzero(before) + np.count_nonzero(after))
    if roundtrip < .95:
        raise ValueError(f"{subject}: test mask lost its shape in MNI transfer (Dice {roundtrip:.3f})")
    temporary = path.with_name(f".{subject}.inprogress.nii.gz")
    sitk.WriteImage(mask, str(temporary))
    temporary.replace(path)
    return path, mask


def pool_to_2mm(values):
    padded = np.pad(values, [(0, length % 2) for length in values.shape])
    z, y, x = (length // 2 for length in padded.shape)
    return padded.reshape(z, 2, y, 2, x, 2).sum(axis=(1, 3, 5), dtype=np.uint8)


def prepare_case(case, group, clinical, template):
    subject = case["subject"]
    label_path, mask = mask_for(case, group, template)
    values = sitk.GetArrayViewFromImage(mask)
    count = int(np.count_nonzero(values))
    if not same_grid(template, mask) or not count or not np.array_equal(np.unique(values), (0, 1)):
        raise ValueError(f"{subject}: expected a binary and nonempty mask on the MNI template grid")
    occupancy = pool_to_2mm(values)
    if int(occupancy.sum()) != count:
        raise ValueError(f"{subject}: voxel totals changed during 2 mm pooling")
    path = OUTPUT / group / "features" / f"{subject}.npz"
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, lesion_voxels_1mm=occupancy)
    temporary.replace(path)
    return {
        "subject": subject, "session": case["session"], **clinical,
        "lesion_volume_native_ml": case["aligned_volume_ml"],
        "mask_mni_1mm": str(label_path), "features_2mm": path.relative_to(OUTPUT).as_posix(),
        "lesion_voxels_mni_1mm": count,
    }


def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    _, groups = load_split()
    subjects = set.union(*groups.values())
    clinical = read_clinical(subjects)
    alignment = json.loads((ARC_T1 / "alignment_qc.json").read_text(encoding="utf-8"))
    index = {case["subject"]: case for case in alignment["cases"]}
    if alignment["failures"] or set(index) != subjects or len(alignment["cases"]) != len(subjects):
        raise ValueError("Alignment records must match all unique ARC participants")
    template_path = TEMPLATE_DIRECTORY / (TEMPLATE_NAME + "T1w.nii.gz")
    template = sitk.ReadImage(str(template_path))
    affine = nib.load(template_path).affine
    pooled_to_original = np.diag([2., 2., 2., 1.])
    pooled_to_original[:3, 3] = .5
    affine_2mm = affine @ pooled_to_original

    (OUTPUT / "test_expert_masks_MNI").mkdir(parents=True, exist_ok=True)
    statistics = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for group, ids in groups.items():
            directory = OUTPUT / group
            (directory / "features").mkdir(parents=True, exist_ok=True)
            jobs = [pool.submit(prepare_case, index[s], group, clinical[s], template) for s in sorted(ids)]
            rows = [job.result() for job in jobs]
            write_json(directory / "participants.json", rows)
            scores = [row["wab_aq"] for row in rows]
            statistics[group] = {
                "participants": len(rows), "wab_aq_min": min(scores), "wab_aq_max": max(scores),
                "wab_aq_median": median(scores), "sex_counts": dict(Counter(row["sex"] for row in rows)),
            }
            print(f"{group}: {len(rows)} paired expert masks and WAB-R AQ scores", flush=True)
    write_json(OUTPUT / "dataset.json", {
        "source": "OpenNeuro ds004884 1.0.2",
        "reference_template": "MNI152NLin2009aSym",
        "group_file": str(SPLIT_PATH),
        "group_file_sha256": hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest(),
        "clinical_target": "wab_aq",
        "clinical_input_columns": ["age_at_stroke", "sex", "lesion_volume_native_ml"],
        "clinical_match": "Participant ID; the source labels contain one WAB-R AQ per participant",
        "mask_source": "ARC T2 expert annotation coregistered to native T1, then to MNI152",
        "input_axis_order": "zyx",
        "input_shape_zyx": [(size + 1) // 2 for size in reversed(template.GetSize())],
        "input_affine_ras_xyz": affine_2mm.tolist(),
        "input_occupancy": "Count of lesion voxels per 2x2x2 block; divide by 8 for CNN input",
        "groups": statistics,
    })
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
