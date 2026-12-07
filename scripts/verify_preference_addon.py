"""Verify the additive release and optionally replay with locally archived weights."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUN = 'results/runs/preference-extension-v1/'
MANIFEST = ROOT / 'planning/preference_extension_release.json'


def sha(value):
    return hashlib.sha256(value).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if bool(args.archive) != bool(args.output):
        parser.error('--archive and --output must be supplied together')
    record = json.loads(MANIFEST.read_text(encoding='utf-8'))
    for name, expected in record['files'].items():
        path = ROOT / name
        if not path.is_file() or sha(path.read_bytes()) != expected:
            raise ValueError(f'Checksum mismatch: {name}')
    print(f"Verified {len(record['files'])} extension files")
    if args.archive is None:
        return
    output = args.output.resolve()
    if output.is_relative_to(ROOT) or output.exists():
        raise ValueError('Choose a new output directory outside the repository.')
    with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(args.archive) as archive:
        target = Path(temp) / 'preference-run'
        shutil.copytree(ROOT / RUN, target)
        for name, expected in record['external_files'].items():
            if not name.startswith(RUN):
                continue
            member = 'NLP-project-main/' + name
            if archive.namelist().count(member) != 1:
                raise ValueError(f'Missing or duplicate archive entry: {member}')
            value = archive.read(member)
            if sha(value) != expected:
                raise ValueError(f'External artifact checksum mismatch: {name}')
            path = target / name[len(RUN):]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
        subprocess.run([sys.executable, str(ROOT / 'scripts/audit_preference_release.py'),
                        '--run-dir', str(target), '--output', str(output)], check=True)


if __name__ == '__main__':
    main()
