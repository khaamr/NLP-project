"""Replay a saved experiment with its original registered documentation and code."""

import argparse
import io
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
REVISION = '58e5f91aab776db715e2faa29f681340a543717f'


def registered_script(value):
    """Accept only a Python script directly inside the archived scripts directory."""
    path = PurePosixPath(value)
    if path.parts != ('scripts', path.name) or path.suffix != '.py' or '\\' in value:
        raise argparse.ArgumentTypeError('use a repository-relative scripts/name.py path')
    return str(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('script', type=registered_script)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    archive = subprocess.run(
        ['git', 'archive', '--format=tar', REVISION], cwd=ROOT, check=True, capture_output=True,
    ).stdout
    with tempfile.TemporaryDirectory(prefix='nlp-registered-') as directory:
        checkout = Path(directory)
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(checkout, filter='data')
        if not (checkout / args.script).is_file():
            parser.error('script is absent from the registered revision')
        if (ROOT / 'data').is_dir():
            (checkout / 'data').symlink_to(ROOT / 'data', target_is_directory=True)
        print(f'Replaying registered source {REVISION[:7]} in a temporary directory.', flush=True)
        return subprocess.run([sys.executable, args.script, *args.arguments], cwd=checkout).returncode


if __name__ == '__main__':
    raise SystemExit(main())
