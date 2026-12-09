"""Fetch the public reference files and stage the optional MATLAB benchmark inputs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

from project_paths import PROJECT_ROOT


HERE = Path(__file__).resolve().parent
TEMPLATE = "tpl-MNI152NLin2009aSym"
CHECKSUMS = {
    "T1w": "e0bdd27231960b3e930e86cf72b0d6bcf4a7d9e5195fb97e4c8f826f8d59c6e7",
    "desc-brain_mask": "6bae185e10e6bcd871e0caedfaa88a362eaefaccab2e81b96f7fa8f36b7ad6f0",
}


def fetch(url, path, expected=None):
    if path.is_file() and (expected is None or hashlib.sha256(path.read_bytes()).hexdigest() == expected):
        return
    temporary = path.with_suffix(".download")
    with urlopen(url, timeout=45) as response, temporary.open("wb") as target:
        shutil.copyfileobj(response, target)
    if expected is not None and hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected checksum for {path.name}")
    temporary.replace(path)


def prepare_comparison():
    directory = HERE / "matlab_python_benchmark"
    project = PROJECT_ROOT / "data"
    processed = project / "processed"
    pilot = processed / "sub-M2012"
    image, mask = pilot / "T1w.nii.gz", pilot / "lesion_in_T1.nii.gz"
    if not image.is_file() or not mask.is_file():
        manifest = json.loads((processed / "ARC_T1" / "alignment_qc.json").read_text())
        row = next(item for item in manifest["cases"] if item["subject"] == "sub-M2012")
        image = project / "ARC" / row["t1_arc_path"]
        mask = processed / "ARC_T1" / row["aligned_mask_path"]
    for zipped, name in ((image, "T1w.nii"), (mask, "lesion_in_T1.nii")):
        temp = directory / (name + ".part")
        with gzip.open(zipped, "rb") as source, temp.open("wb") as target:
            shutil.copyfileobj(source, target)
        temp.replace(directory / name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    target = HERE / "mni152_2009a_sym"
    target.mkdir(exist_ok=True)
    for suffix, digest in CHECKSUMS.items():
        name = f"{TEMPLATE}_res-1_{suffix}.nii.gz"
        fetch(f"https://templateflow.s3.amazonaws.com/{TEMPLATE}/{name}", target / name, digest)
    fetch("https://codeload.github.com/OpenNeuroDatasets/ds004884/tar.gz/refs/tags/1.0.2",
          HERE / "arc_1_0_2_repository.tar.gz")
    if args.benchmark:
        prepare_comparison()


if __name__ == "__main__":
    main()
