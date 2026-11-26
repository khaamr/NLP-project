"""
    Check that notebook verification catches saved execution failures.
"""

import tempfile
import unittest
from pathlib import Path

import nbformat

from scripts.verify_project import validate_notebooks


class NotebookCheckTests(unittest.TestCase):
    def test_missing_notebooks_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'no notebooks'):
            validate_notebooks([])

    def test_saved_traceback_is_rejected_in_any_notebook(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ('clean.ipynb', 'failed.ipynb')]
            clean = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell('print(1)')])
            failed = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell('1 / 0', outputs=[
                nbformat.v4.new_output('error', ename='ZeroDivisionError', evalue='division by zero',
                                       traceback=['ZeroDivisionError: division by zero'])])])
            nbformat.write(clean, paths[0])
            nbformat.write(failed, paths[1])
            with self.assertRaisesRegex(ValueError, 'failed.ipynb'):
                validate_notebooks(paths)

    def test_successful_outputs_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'clean.ipynb'
            output = nbformat.v4.new_output('stream', name='stdout', text='verified\n')
            notebook = nbformat.v4.new_notebook(cells=[
                nbformat.v4.new_code_cell('print("verified")', execution_count=1, outputs=[output])])
            nbformat.write(notebook, path)
            checked = validate_notebooks([path])
            self.assertEqual(checked[0].cells[0].outputs[0].text, 'verified\n')


if __name__ == '__main__':
    unittest.main()
