
from project_paths import PROJECT_ROOT
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen
import csv
import hashlib
import io
import re
import shutil
import tarfile
from time import sleep


ARCHIVE = Path(__file__).with_name('arc_1_0_2_repository.tar.gz')
DESTINATION = Path(str(PROJECT_ROOT / "data" / "ARC"))
S3 = 'https://s3.amazonaws.com/openneuro.org/ds004884/'
ANNEX = re.compile(r'SHA256E-s(\d+)--([0-9a-f]{64})\.nii\.gz(?:/|$)')


def inventory(archive):
    members = {}
    for entry in archive:
        parts = PurePosixPath(entry.name).parts
        if not parts or parts[0] != 'ds004884-1.0.2' or '..' in parts:
            raise ValueError(f'Unexpected snapshot path: {entry.name}')
        if len(parts) > 1:
            members['/'.join(parts[1:])] = entry

    clinical = archive.extractfile(members['participants.tsv']).read()
    participants = {}
    for row in csv.DictReader(io.StringIO(clinical.decode('utf-8-sig')), delimiter='\t'):
        try:
            if 0 <= float(row['wab_aq']) <= 100:
                participants[row['participant_id']] = row
        except (TypeError, ValueError):
            continue

    t1_scans = {}
    for name in members:
        if name.startswith('sub-') and '/anat/' in name and name.endswith('_T1w.nii.gz'):
            t1_scans.setdefault(name.rsplit('/', 1)[0], []).append(name)

    cases = {}
    for mask in sorted(members):
        if not mask.startswith('derivatives/lesion_masks/') or not mask.endswith('_T2w_desc-lesion_mask.nii.gz'):
            continue
        source_image = mask.removeprefix('derivatives/lesion_masks/').replace('_desc-lesion_mask.nii.gz', '.nii.gz')
        subject = source_image.split('/')[0]
        t1 = t1_scans.get(source_image.rsplit('/', 1)[0], [])
        if source_image not in members or len(t1) != 1 or subject not in participants:
            continue
        if subject in cases:
            raise ValueError(f'Multiple eligible mask sessions for {subject}')
        cases[subject] = (t1[0], source_image, mask)

    expected_files = {}
    for name in (name for group in cases.values() for name in group):
        entry = members[name]
        match = ANNEX.search(entry.linkname) if entry.issym() else None
        if not match:
            raise ValueError(f'Missing reference checksum: {name}')
        expected_files[name] = (int(match[1]), match[2])

    metadata_names = {
        'participants.tsv', 'participants.json', 'dataset_description.json',
        'README', 'README.md', 'CHANGES', 'derivatives/lesion_masks/dataset_description.json',
    }
    metadata_names.update(name.removesuffix('.nii.gz') + '.json' for name in expected_files)
    for subject, scans in cases.items():
        session = scans[1].split('/')[1]
        metadata_names.update({
            f'{subject}/{subject}_sessions.tsv',
            f'{subject}/{session}/{subject}_{session}_scans.tsv',
        })
    metadata = {name: archive.extractfile(members[name]).read()
                for name in sorted(metadata_names) if name in members and members[name].isfile()}
    return cases, expected_files, metadata


def verify_file(path, expected_size, expected_hash):
    if not path.is_file() or path.stat().st_size != expected_size:
        return False
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest() == expected_hash


def download_file(name, expected):
    size, sha256 = expected
    path = DESTINATION / name
    if path.exists():
        if verify_file(path, size, sha256):
            return 'existing'
        raise ValueError(f'Existing file differs from snapshot: {name}')

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.part')
    for attempt in range(3):
        try:
            checksum = hashlib.sha256()
            count = 0
            with urlopen(S3 + quote(name, safe='/'), timeout=35) as source, temporary.open('wb') as target:
                while block := source.read(1024 * 1024):
                    target.write(block)
                    checksum.update(block)
                    count += len(block)
                    if count > size:
                        raise ValueError(f'Download exceeds expected size: {name}')
            if count != size or checksum.hexdigest() != sha256:
                raise ValueError(f'Download differs from the version 1.0.2 checksum: {name}')
            temporary.replace(path)
            return 'new'
        except (OSError, ValueError):
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def main():
    parser = ArgumentParser()
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    with tarfile.open(ARCHIVE) as archive:
        cases, expected, metadata = inventory(archive)
    size = sum(value[0] for value in expected.values())
    print(f'{len(cases)} eligible cases; {len(expected)} NIfTI files; {size / 1024**3:.2f} GiB; '
          f'{len(metadata)} BIDS/clinical metadata files', flush=True)
    print('Destination:', DESTINATION, flush=True)
    if not args.download:
        return
    if shutil.disk_usage(DESTINATION.anchor).free < size + 1024**3:
        raise OSError('Not enough free space for the ARC download and a 1 GiB margin.')

    for name, contents in metadata.items():
        path = DESTINATION / name
        if path.exists() and path.read_bytes() != contents:
            raise ValueError(f'Existing metadata differs from snapshot: {name}')
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + '.part')
            temporary.write_bytes(contents)
            temporary.replace(path)

    counts = {'existing': 0, 'new': 0}
    failures = []
    ordered = [name for group in cases.values() for name in group]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(download_file, name, expected[name]): name for name in ordered}
        for count, future in enumerate(as_completed(futures), 1):
            try:
                counts[future.result()] += 1
            except Exception as error:
                failures.append(f'{futures[future]}: {error}')
            if count % 30 == 0 or count == len(ordered):
                print(f'Checked {count}/{len(ordered)} files; new {counts["new"]}; '
                      f'previously verified {counts["existing"]}; failed {len(failures)}', flush=True)

    if failures:
        for failure in failures:
            print('ERROR:', failure, flush=True)
        raise SystemExit(1)
    print(f'COMPLETE: {len(cases)} cases, all {len(expected)} NIfTI files matched version 1.0.2 SHA-256.', flush=True)


if __name__ == '__main__':
    main()
