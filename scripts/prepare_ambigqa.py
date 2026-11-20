"""
    Research-prototype download checks for the pinned AmbigQA sources.
"""

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def fetch(url, path, expected):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError('download checksum mismatch')
        with path.open('xb') as stream:
            stream.write(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('cached source checksum mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--provenance', type=Path, default=ROOT/'planning/ambigqa_provenance.json')
    args = parser.parse_args()
    record = json.loads(args.provenance.read_bytes())
    archive = args.cache_dir/'ambignq_light.zip'
    fetch(record['data_url'], archive, record['archive_sha256'])
    with zipfile.ZipFile(archive) as release:
        for basename, expected in record['data_sha256'].items():
            matches = [name for name in release.namelist() if Path(name).name == basename]
            if len(matches) != 1:
                raise ValueError('unexpected release layout')
            content = release.read(matches[0])
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError('extracted dataset checksum mismatch')
            output = args.cache_dir/basename
            if output.exists() and output.read_bytes() != content:
                raise ValueError('existing dataset differs from the frozen source')
            if not output.exists():
                with output.open('xb') as stream:
                    stream.write(content)
        license_text = release.read('LICENSE')
        if hashlib.sha256(license_text).hexdigest() != record['license_text_sha256']:
            raise ValueError('release license changed')
        license_path = args.cache_dir/'LICENSE'
        if not license_path.exists():
            with license_path.open('xb') as stream:
                stream.write(license_text)
    for name, expected in record['official_files_sha256'].items():
        url = f"https://raw.githubusercontent.com/shmsw25/AmbigQA/{record['official_revision']}/{name}"
        fetch(url, args.cache_dir/'official'/name, expected)
    print('verified AmbigNQ data, release license, and pinned authors scorer')


if __name__ == '__main__':
    main()
