"""Apply the ATLAS nnU-Net input plans to both ARC development partitions."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import shutil

from arc_finetune_dataset import CONFIGURATION, PLANS_NAME, PREPROCESSED, RAW_DATASET, freeze, load_split
from arc_finetune_train import set_environment, verify_preprocessed


@lru_cache(maxsize=1)
def plan():
    set_environment()
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    manager = PlansManager(str(PREPROCESSED / f"{PLANS_NAME}.json"))
    configuration = manager.get_configuration(CONFIGURATION)
    dataset = json.loads((RAW_DATASET / "dataset.json").read_text(encoding="utf-8"))
    return manager, configuration, dataset


def prepare_case(subject):
    manager, configuration, dataset = plan()
    folder = PREPROCESSED / configuration.data_identifier
    suffixes = (".b2nd", "_seg.b2nd", ".pkl")
    target = [folder / (subject + suffix) for suffix in suffixes]
    if not all(path.is_file() and path.stat().st_size > 0 for path in target):
        staging = folder / ".staging"
        staging.mkdir(parents=True, exist_ok=True)
        image = RAW_DATASET / "imagesTr" / f"{subject}_0000.nii.gz"
        label = RAW_DATASET / "labelsTr" / f"{subject}.nii.gz"
        processor = configuration.preprocessor_class(verbose=False)
        processor.run_case_save(str(staging / subject), [str(image)], str(label), manager, configuration, dataset)
        for path in target:
            (staging / path.name).replace(path)
    gt = PREPROCESSED / "gt_segmentations" / f"{subject}.nii.gz"
    if not gt.is_file():
        temporary = gt.with_suffix(".inprogress")
        shutil.copyfile(RAW_DATASET / "labelsTr" / gt.name, temporary)
        temporary.replace(gt)
    return subject


def main():
    set_environment()
    from nnunetv2.experiment_planning.plan_and_preprocess_api import extract_fingerprint_dataset

    _, configuration, dataset = plan()
    _, groups = load_split()
    cases = sorted(groups["train"] | groups["validation"])
    if dataset["numTraining"] != len(cases):
        raise ValueError("ARC development dataset count does not match its locked split")
    freeze(PREPROCESSED / "dataset.json", dataset)
    (PREPROCESSED / configuration.data_identifier).mkdir(exist_ok=True)
    (PREPROCESSED / "gt_segmentations").mkdir(exist_ok=True)
    if not (PREPROCESSED / "dataset_fingerprint.json").is_file():
        extract_fingerprint_dataset(502, num_processes=4, check_dataset_integrity=True, clean=False, verbose=False)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(prepare_case, subject) for subject in cases]
        for index, future in enumerate(as_completed(jobs), 1):
            future.result()
            if index % 20 == 0 or index == len(cases):
                print(f"nnU-Net input patches prepared: {index}/{len(cases)}", flush=True)
    verify_preprocessed()


if __name__ == "__main__":
    main()
