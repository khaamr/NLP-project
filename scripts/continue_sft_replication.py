"""Run one stage of the frozen SFT replication in a fresh process."""

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_fixed import digest, read_json, write_json
from scripts.run_sft_replication import (
    ADAPTER_FILES, SEEDS, check_snapshot, check_training, collect, metadata, registered,
    runtime, samples, summarize, train_seed,
)


MEMORY_FRACTION = 0.65


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'collect', 'summarize'))
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--checkpoint-dir', type=Path, default=ROOT / 'checkpoints/sft-replication-v1')
    args = parser.parse_args()
    if args.stage == 'train' and args.seed is None:
        parser.error('provide a seed for training')
    if args.stage != 'summarize' and args.snapshot is None:
        parser.error('provide the registered base snapshot')

    manifest, preflight, train, datasets = samples(args.data_dir)
    information = metadata(manifest, preflight, train, datasets)
    registration, fingerprint = registered(args.run_dir, information)
    if args.stage == 'summarize':
        path = args.run_dir / 'summary.json'
        write_json(path, summarize(args.run_dir, datasets, registration, fingerprint))
        print('Saved', path, flush=True)
        return

    import torch

    if (registration['environment'] != runtime('cuda')
            or registration['snapshot_sha256'] != check_snapshot(args.snapshot, preflight)):
        raise ValueError('checkpoint or runtime differs from registration')
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    if args.stage == 'train':
        train_seed(args, registration, fingerprint, train, args.seed)
        return

    method = 'base' if args.seed is None else f'seed-{args.seed}'
    path = args.run_dir / f'{method}-predictions.json'
    if path.exists():
        raise FileExistsError(path)
    adapter, hashes = None, None
    if args.seed is not None:
        record = read_json(args.run_dir / f'{method}-training.json')
        check_training(record, args.seed, registration, fingerprint)
        adapter = args.checkpoint_dir / method / 'adapter'
        hashes = {name: digest(adapter / name) for name in ADAPTER_FILES}
        if hashes != record['adapter_sha256']:
            raise ValueError(f'adapter hashes differ for {method}')
    collect(args, path, method, datasets, registration, fingerprint, adapter, hashes)


if __name__ == '__main__':
    main()
