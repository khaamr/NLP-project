"""Download pinned diagnostic sources and recover the author's AmbigQA mirror."""

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abstention_fixed import digest, read_json


PLAN = ROOT / 'planning/benchmark_extension_sources_v1.json'


def reconstruct_ambigqa(path):
    import pyarrow.parquet as pq

    outputs = {}
    for split in ('train', 'validation'):
        result = []
        for row in pq.read_table(path / f'{split}.parquet').to_pylist():
            annotations = []
            source = row['annotations']
            for i, kind in enumerate(source['type']):
                item = {'type': kind}
                if kind == 'singleAnswer':
                    item['answer'] = source['answer'][i]
                else:
                    pairs = source['qaPairs'][i]
                    item['qaPairs'] = [{'question': q, 'answer': a}
                                       for q, a in zip(pairs['question'], pairs['answer'], strict=True)]
                annotations.append(item)
            if split == 'validation':
                result.append({'annotations': annotations, 'id': row['id'], 'question': row['question']})
            else:
                result.append({'id': row['id'], 'question': row['question'], 'annotations': annotations})
        name = 'dev_light.json' if split == 'validation' else 'train_light.json'
        outputs[name] = json.dumps(result, ensure_ascii=split == 'validation').encode()
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    plan = read_json(PLAN)
    for name, spec in plan['files'].items():
        path = ROOT / name
        if path.exists() and digest(path) == spec['sha256']:
            continue
        if args.verify_only or not spec.get('url'):
            continue
        with urllib.request.urlopen(spec['url'], timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != spec['sha256']:
            raise ValueError(f'download hash differs: {name}')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if not args.verify_only:
        for name, content in reconstruct_ambigqa(ROOT / 'data/ambigqa').items():
            path = ROOT / 'data/ambigqa' / name
            if hashlib.sha256(content).hexdigest() != plan['files'][str(path.relative_to(ROOT))]['sha256']:
                raise ValueError('AmbigQA reconstruction differs')
            path.write_bytes(content)
        base = ROOT / 'data/benchmark-extensions/nltk'
        with zipfile.ZipFile(base / 'tokenizers/punkt_tab.zip') as archive:
            for member in archive.namelist():
                if member.startswith('punkt_tab/english/'):
                    archive.extract(member, base / 'tokenizers')
        (ROOT / 'data/benchmark-extensions/ifeval/instruction_following_eval/__init__.py').touch()
    for name, spec in plan['files'].items():
        if digest(ROOT / name) != spec['sha256']:
            raise ValueError(f'missing or changed prepared source: {name}')
    print('Verified', len(plan['files']), 'source, checker and tokenizer files.')


if __name__ == '__main__':
    main()
