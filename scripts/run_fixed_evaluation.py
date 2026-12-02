"""Run the frozen SQuAD and BBH prompting/LoRA comparison in stages."""

import argparse
import platform
import sys
import time
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_core import load_bbh_disambiguation, load_squad
from abstention_fixed import (
    BBH_DATASET, BBH_HEADER, HOLDOUT_PATH, PREFLIGHT_PATH, SOURCES, check_sources, digest,
    fixed_development, fixed_holdouts, fixed_messages, generate_sample, holdout_pools,
    read_json, rows_by_id, sample_metrics, write_json,
)
from abstention_models import encode_training_example, load_local_model, train_lora
from scripts.preflight_squad import MODEL_ID, MODEL_REVISION, prompt_lengths


WEIGHTS_SHA256 = 'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe'
PROTOCOL = 'planning/prompting_lora_v1.md'
FROZEN_FILES = ('abstention_core.py', 'abstention_fixed.py', 'abstention_models.py',
                'abstention_uncertainty.py', 'scripts/preflight_squad.py',
                'scripts/run_fixed_evaluation.py', 'scripts/summarize_fixed_evaluation.py',
                PROTOCOL, str(HOLDOUT_PATH.relative_to(ROOT).as_posix()),
                str(PREFLIGHT_PATH.relative_to(ROOT).as_posix()))
PROMPTS = ('forced', 'abstention')
ADAPTER_FILES = ('adapter_config.json', 'adapter_model.safetensors')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def runtime(device):
    import torch

    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use a CUDA build of PyTorch or register a CPU run')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    return {'python': platform.python_version(), 'device': device, 'dtype': 'float32',
            'gpu': torch.cuda.get_device_name() if device == 'cuda' else None,
            'cuda': torch.version.cuda if device == 'cuda' else None,
            'matmul_precision': 'highest',
            'packages': {name: version(name) for name in (
                'torch', 'transformers', 'peft', 'tokenizers', 'numpy', 'safetensors',
                'accelerate', 'scikit-learn')}}


def check_snapshot(snapshot, preflight):
    if snapshot.name != MODEL_REVISION:
        raise ValueError('supply a local snapshot directory named by the pinned Qwen revision')
    files = {**preflight['model']['snapshot_files_sha256'], 'model.safetensors': WEIGHTS_SHA256}
    for name, checksum in files.items():
        if digest(snapshot / name) != checksum:
            raise ValueError(f'pinned model file differs: {name}')
    return files


def start_model(snapshot, environment, seed):
    import torch

    torch.manual_seed(seed)
    model, tokenizer = load_local_model(str(snapshot.resolve()), MODEL_REVISION, environment['device'])
    if environment['device'] == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    return model, tokenizer


def peak_memory(environment):
    import torch

    return torch.cuda.max_memory_allocated() / 2**20 if environment['device'] == 'cuda' else None


def current_hashes():
    return {name: digest(ROOT / name) for name in FROZEN_FILES}


def registered_run(run_dir):
    path = run_dir / 'registration.json'
    registration = read_json(path)
    code_path = run_dir / 'code_sha256.json'
    if digest(code_path) != registration['code_manifest_sha256'] or read_json(code_path) != current_hashes():
        raise ValueError('registered code or inputs changed; review and version any deviation')
    return registration, digest(path)


def prompt_pilot(args, output, manifest, preflight, environment):
    dataset = 'ambiguity'
    historical = read_json(ROOT / 'results/small_comparison.json')
    ids = historical['base_ambiguity']['evaluation_ids']
    pool = load_bbh_disambiguation(args.data_dir / SOURCES[dataset])
    rows = rows_by_id(pool, ids, 32, 'historical BBH')
    reserved = rows_by_id(pool, manifest['datasets'][dataset]['question_ids'], 128, dataset)
    if {r['group'] for r in rows} & {r['group'] for r in reserved}:
        raise ValueError('pilot overlaps the holdout')
    started = time.monotonic()
    model, tokenizer = start_model(args.snapshot, environment, preflight['lora']['seed'])
    variants = {}
    for variant in ('legacy', 'clean', 'examples'):
        builder = partial(fixed_messages, bbh_prompt=variant)
        predictions = {prompt: generate_sample(model, tokenizer, rows, prompt, builder, preflight['decoding'])
                       for prompt in PROMPTS}
        metrics = {prompt: sample_metrics(records) for prompt, records in predictions.items()}
        variants[variant] = {'metrics': metrics, 'predictions': predictions}
        for prompt, result in metrics.items():
            print(variant, prompt, 'accepted', result['accepted'], 'correct answers', result['correct_answers'],
                  'abstention recall', result['abstention_recall'], 'invalid rate', result['invalid_output_rate'],
                  flush=True)
    write_json(output, {'purpose': 'historical BBH prompt development; no holdout generation',
                        'revision': MODEL_REVISION, 'environment': environment, 'ids': ids,
                        'prompt_code_sha256': digest(ROOT / 'abstention_fixed.py'), 'variants': variants,
                        'generation_code_sha256': digest(ROOT / 'abstention_models.py'),
                        'elapsed_seconds': time.monotonic() - started, 'peak_cuda_mib': peak_memory(environment)})


def choose_bbh_prompt(variants):
    def preference(variant):
        metrics = variants[variant]['metrics']
        forced, abstention = metrics['forced'], metrics['abstention']
        return (abstention['correct_answers'] > 0 and abstention['abstention_recall'] > 0,
                abstention['system_accuracy'], forced['system_accuracy'],
                -(forced['invalid_output_rate'] + abstention['invalid_output_rate']))

    return max(('clean', 'examples'), key=preference)


def preflight_samples(tokenizer, samples, builder, decoding):
    unavailable, maxima = {}, {}
    for name, rows in samples.items():
        lengths = {row['id']: prompt_lengths(row, tokenizer, builder) for row in rows}
        unavailable[name] = {qid: counts for qid, counts in lengths.items()
                             if max(counts.values()) > decoding['max_input_tokens']}
        maxima[name] = {prompt: max(counts[prompt] for counts in lengths.values()) for prompt in PROMPTS}
    return unavailable, maxima


def register(args, output, manifest, preflight, environment, snapshot_files):
    from transformers import AutoTokenizer

    pilot_path = args.pilot_record
    pilot = read_json(pilot_path)
    historical = read_json(ROOT / 'results/small_comparison.json')
    if (pilot['prompt_code_sha256'] != digest(ROOT / 'abstention_fixed.py')
            or pilot['generation_code_sha256'] != digest(ROOT / 'abstention_models.py')
            or pilot['ids'] != historical['base_ambiguity']['evaluation_ids']
            or pilot['revision'] != MODEL_REVISION or pilot['environment'] != environment):
        raise ValueError('replay the historical BBH pilot on the exact prompt code and runtime before registering')
    bbh_prompt = choose_bbh_prompt(pilot['variants'])
    builder = partial(fixed_messages, bbh_prompt=bbh_prompt)
    train = load_squad(args.data_dir / 'train-v2.0.json')
    development = fixed_development(train, preflight)
    holdout = fixed_holdouts(holdout_pools(args.data_dir, references=False), manifest, train)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    decoding = preflight['decoding']
    config = read_json(args.snapshot / 'config.json')
    if decoding['max_input_tokens'] + decoding['max_new_tokens'] > config['max_position_embeddings']:
        raise ValueError('declared token budget exceeds the model context')
    holdout_unavailable, holdout_maxima = preflight_samples(tokenizer, holdout, builder, decoding)
    dev_unavailable, dev_maxima = preflight_samples(
        tokenizer, {role: development[role] for role in ('tune', 'calibrate', 'policy')}, builder, decoding)
    if any(dev_unavailable.values()):
        raise ValueError('a frozen development prediction prompt exceeds the token budget')
    training_lengths = [len(encode_training_example(tokenizer, row, decoding['max_input_tokens'])['input_ids'])
                        for row in development['train']]
    code_path = args.run_dir / 'code_sha256.json'
    hashes = current_hashes()
    if code_path.exists():
        if read_json(code_path) != hashes:
            raise ValueError('use a new run directory after a failed registration with different code')
    else:
        write_json(code_path, hashes)
    template_rows = {
        'squad': {'id': 'template', 'dataset': 'squad2', 'context': '{context}', 'question': '{question}'},
        'ambiguity': {'id': 'template', 'dataset': BBH_DATASET, 'question': BBH_HEADER + '\n{question_body}'},
    }
    templates = {name: {prompt: builder(row, prompt == 'abstention') for prompt in PROMPTS}
                 for name, row in template_rows.items()}
    write_json(output, {
        'schema_version': 1, 'registered_at_utc': utc_now(), 'protocol': PROTOCOL,
        'code_manifest_sha256': digest(code_path), 'source_sha256': manifest['source_sha256'],
        'model': {'id': MODEL_ID, 'revision': MODEL_REVISION, 'file_sha256': snapshot_files},
        'environment': environment, 'decoding': decoding, 'lora': preflight['lora'],
        'bbh_prompt': bbh_prompt, 'development_pilot_sha256': digest(pilot_path), 'message_templates': templates,
        'development_ids': {name: [r['id'] for r in rows] for name, rows in development.items()},
        'holdout_ids': {name: [r['id'] for r in rows] for name, rows in holdout.items()},
        'holdout_unavailable': holdout_unavailable, 'max_holdout_prompt_lengths': holdout_maxima,
        'max_development_prompt_lengths': dev_maxima, 'max_training_sequence_length': max(training_lengths),
        'comparisons': {'paired_resamples': 5000, 'seed': 42, 'confidence_level': .95},
    })
    print('registered BBH prompt:', bbh_prompt, '| longest holdout inputs:', holdout_maxima, flush=True)


def train_adapter(args, output, registration, registration_sha256, rows, environment):
    import torch

    started_at, start = utc_now(), time.monotonic()
    settings = registration['lora']
    max_length = registration['decoding']['max_input_tokens']
    model, tokenizer = start_model(args.snapshot, environment, settings['seed'])
    for row in rows:
        encoded = encode_training_example(tokenizer, row, max_length)
        labels = encoded['labels']
        prefix = labels.count(-100)
        if (not 0 < prefix < len(labels) - 1 or labels[:prefix] != [-100] * prefix
                or labels[prefix:] != encoded['input_ids'][prefix:] or labels[-1] != tokenizer.eos_token_id):
            raise ValueError(f"incorrect target mask on {row['id']}")
    base_weight = model.model.layers[0].self_attn.q_proj.weight
    base_before = base_weight.detach().cpu().clone()
    adapter, details = train_lora(model, tokenizer, rows, rank=settings['rank'],
                                  learning_rate=settings['learning_rate'], epochs=settings['epochs'],
                                  accumulation_steps=settings['accumulation_steps'], max_length=max_length,
                                  seed=settings['seed'])
    if not torch.equal(base_before, base_weight.detach().cpu()) or base_weight.requires_grad:
        raise RuntimeError('the sampled base weight was not frozen')
    updated = [p for n, p in adapter.named_parameters() if '.lora_B.' in n]
    if not all(p.isfinite().all().item() for p in updated) or not any(p.count_nonzero().item() for p in updated):
        raise RuntimeError('LoRA output matrices must receive finite nonzero updates')
    config = adapter.peft_config['default']
    config.base_model_name_or_path = MODEL_ID
    config.revision = MODEL_REVISION
    args.adapter_dir.mkdir(parents=True, exist_ok=False)
    adapter.save_pretrained(args.adapter_dir, safe_serialization=True)
    count_abstain = sum(r['should_abstain'] for r in rows)
    write_json(output, {'registration_sha256': registration_sha256, 'started_at_utc': started_at,
                        'training_ids': [r['id'] for r in rows], 'abstention_targets': count_abstain,
                        'answer_targets': len(rows) - count_abstain, **details,
                        'checks': {'prompt_mask_all_rows': True, 'sampled_base_weight_unchanged': True,
                                   'finite_nonzero_adapter_update': True},
                        'elapsed_seconds': time.monotonic() - start, 'peak_cuda_mib': peak_memory(environment),
                        'adapter_sha256': {f: digest(args.adapter_dir / f) for f in ADAPTER_FILES}})
    print('saved LoRA adapter:', args.adapter_dir, '| updates:', details['optimizer_steps'], flush=True)


def collect_predictions(args, output, registration, registration_sha256, samples, environment):
    adapter_sha256 = None
    if args.model == 'lora':
        training = read_json(args.run_dir / 'training.json')
        adapter_sha256 = {f: digest(args.adapter_dir / f) for f in ADAPTER_FILES}
        if (training['registration_sha256'] != registration_sha256
                or training['training_ids'] != registration['development_ids']['train']
                or training['adapter_sha256'] != adapter_sha256):
            raise ValueError('adapter does not match this registered training run')
    scope = 'development' if args.stage == 'develop' else 'holdout'
    expected = registration[f'{scope}_ids']
    if any([row['id'] for row in rows] != expected[name] for name, rows in samples.items()):
        raise ValueError('sample differs from the registered IDs or order')
    started_at, start = utc_now(), time.monotonic()
    model, tokenizer = start_model(args.snapshot, environment, registration['lora']['seed'])
    if args.model == 'lora':
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_dir, local_files_only=True).eval()
    builder = partial(fixed_messages, bbh_prompt=registration['bbh_prompt'])
    prompts = ('forced',) if scope == 'development' else PROMPTS
    records = {}
    for name, rows in samples.items():
        unavailable = registration['holdout_unavailable'][name] if scope == 'holdout' else None
        records[name] = {}
        for prompt in prompts:
            records[name][prompt] = generate_sample(model, tokenizer, rows, prompt, builder,
                                                    registration['decoding'], unavailable)
            print('collected', args.model, name, prompt, len(rows), 'rows', flush=True)
    write_json(output, {'model': args.model, 'scope': scope, 'registration_sha256': registration_sha256,
                        'adapter_sha256': adapter_sha256, 'started_at_utc': started_at, 'records': records,
                        'elapsed_seconds': time.monotonic() - start, 'peak_cuda_mib': peak_memory(environment)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('pilot', 'register', 'develop', 'train', 'evaluate'))
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--pilot-record', type=Path)
    parser.add_argument('--model', choices=('base', 'lora'), default='base')
    parser.add_argument('--adapter-dir', type=Path)
    args = parser.parse_args()
    filename = {'pilot': 'prompt-pilot.json', 'register': 'registration.json', 'train': 'training.json',
                'develop': f'{args.model}-development.json', 'evaluate': f'{args.model}-holdout.json'}[args.stage]
    output = args.run_dir / filename
    if output.exists():
        parser.error(f'output already exists: {output}')
    if args.stage == 'register' and args.pilot_record is None:
        parser.error('register requires --pilot-record from the separate historical prompt pilot')
    if (args.stage == 'train' or args.model == 'lora') and args.adapter_dir is None:
        parser.error('provide --adapter-dir to save or load the trained adapter')
    if args.stage == 'train' and args.adapter_dir.exists():
        parser.error('provide a new adapter directory for training')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    manifest, preflight = check_sources(args.data_dir)
    snapshot_files = check_snapshot(args.snapshot, preflight)
    environment = runtime(args.device)
    if args.stage == 'pilot':
        prompt_pilot(args, output, manifest, preflight, environment)
    elif args.stage == 'register':
        register(args, output, manifest, preflight, environment, snapshot_files)
    else:
        registration, registration_sha256 = registered_run(args.run_dir)
        if registration['environment'] != environment or registration['model']['file_sha256'] != snapshot_files:
            raise ValueError('execution must use the registered runtime and snapshot')
        train = load_squad(args.data_dir / 'train-v2.0.json')
        if args.stage == 'evaluate':
            samples = fixed_holdouts(holdout_pools(args.data_dir, references=True), manifest, train)
        else:
            samples = fixed_development(train, preflight)
        if args.stage == 'train':
            train_adapter(args, output, registration, registration_sha256, samples['train'], environment)
        else:
            samples.pop('train', None)
            collect_predictions(args, output, registration, registration_sha256, samples, environment)
    print('saved:', output, flush=True)


if __name__ == '__main__':
    main()
