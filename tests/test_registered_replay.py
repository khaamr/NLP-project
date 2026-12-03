"""Check that documentation edits do not replace registered experiment inputs."""

import argparse
import importlib.util
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('replay_registered', ROOT / 'scripts/replay_registered.py')
REPLAY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPLAY)


class RegisteredReplayTests(unittest.TestCase):
    def test_script_stays_inside_scripts(self):
        self.assertEqual(REPLAY.registered_script('scripts/run_math_control.py'), 'scripts/run_math_control.py')
        for value in ('/tmp/run.py', '../run.py', 'scripts/../run.py', 'scripts/nested/run.py', 'scripts/run.sh'):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                REPLAY.registered_script(value)

    def test_original_protocol_hashes_remain_available(self):
        import hashlib
        import json

        registration = json.loads((ROOT / 'results/runs/benchmark-extensions-v1/registration.json').read_text())
        expected = registration['code_sha256']['planning/benchmark_extensions_protocol_v1.md']
        original = subprocess.run(
            ['git', 'show', f'{REPLAY.REVISION}:planning/benchmark_extensions_protocol_v1.md'],
            cwd=ROOT, check=True, capture_output=True,
        ).stdout
        self.assertEqual(hashlib.sha256(original).hexdigest(), expected)


if __name__ == '__main__':
    unittest.main()
