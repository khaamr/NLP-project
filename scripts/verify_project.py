"""
    Run numerical and artifact checks without model downloads.
"""

import argparse
import ast
import hashlib
import io
import json
import sys
import tokenize
import unittest
from pathlib import Path

import nbformat

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))


def validate_notebooks(paths):
    """
        Reject missing notebooks and saved execution errors before release.
    """
    if not paths:
        raise ValueError('no notebooks found for verification')
    notebooks = []
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == 'code' and any(output.output_type == 'error' for output in cell.outputs):
                raise ValueError(f'saved execution error in {path.name}, cell {cell.id}')
        notebooks.append(notebook)
    return notebooks


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-dir',type=Path,help='optionally recheck original dataset hashes and answer spans')
    args=parser.parse_args()
    suite=unittest.defaultTestLoader.discover(str(root/'tests'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    notebooks = validate_notebooks(sorted((root / 'notebooks').glob('*.ipynb')))
    external_dirs = {root / name for name in ('.venv', 'data', 'checkpoints')}
    if args.data_dir and args.data_dir.resolve() != root:
        external_dirs.add(args.data_dir.resolve())
    sources = [p.read_text(encoding='utf-8') for p in root.rglob('*.py')
               if not external_dirs.intersection(p.parents)]
    sources += [cell.source for notebook in notebooks for cell in notebook.cells if cell.cell_type == 'code']
    for source in sources:
        ast.parse(source)
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type==tokenize.COMMENT:
                comment=token.string[1:]
                assert not comment.startswith(' ') and comment==comment.lower(),'comment style mismatch'
    manifest=json.loads((root/'planning/artifact_checksums.json').read_text())
    for name,expected in manifest.items():
        actual=hashlib.sha256((root/name).read_bytes()).hexdigest()
        assert actual==expected,f'artifact checksum mismatch: {name}'
    if args.data_dir:
        from abstention_core import load_squad,load_bbh_disambiguation,split_context_groups
        provenance=json.loads((root/'planning/data_provenance.json').read_text())
        for item in provenance:
            path=args.data_dir/item['file']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'],f'data changed: {path.name}'
        train=load_squad(args.data_dir/'train-v2.0.json')
        evaluation=load_squad(args.data_dir/'dev-v2.0.json')
        ambiguity=load_bbh_disambiguation(args.data_dir/'disambiguation_qa.json')
        split_context_groups(train)
        assert not ({r['group'] for r in train}&{r['group'] for r in evaluation})
        assert (len(train),len(evaluation),len(ambiguity))==(130319,11873,250)
    print(f'verified: {result.testsRun} tests, {len(notebooks)} notebook schemas, syntax, comments, and {len(manifest)} artifact hashes')


if __name__=='__main__':
    main()
