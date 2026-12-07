"""Register, train and replay a matched SFT/DPO extension of the scaling study."""

import argparse
import csv
import gc
import math
import os
import time
import random
import sys
from collections import Counter
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_core import load_squad, risk_coverage, split_context_groups
from abstention_fixed import (check_sources, digest, fixed_development, fixed_holdouts, fixed_messages,
                              generate_sample, holdout_pools, read_json, rows_by_id, sample_metrics)
from abstention_models import build_messages
from abstention_uncertainty import group_resamples, interval_summary
from scripts.compare_bbh_model_sizes import sentence_group
from scripts.run_fixed_evaluation import ADAPTER_FILES, runtime, utc_now
from scripts.run_sft_replication import replay_row

PARENT = 'results/runs/sft-robustness-v1/training_scaling_v1'
PROBE = 'results/runs/answerability-probe-v2/registration.json'
PROTOCOL = 'planning/preference_extension_v1.md'
BBH_AUDIT = 'results/runs/bbh-template-sensitivity-v1/audit.json'
CHUNK = 32
FROZEN = (PROTOCOL, 'scripts/run_preference_extension.py', 'abstention_core.py', 'abstention_fixed.py',
          'abstention_models.py', 'abstention_uncertainty.py', 'scripts/run_sft_replication.py',
          'scripts/run_fixed_evaluation.py', 'scripts/compare_bbh_model_sizes.py', PROBE,
          f'{PARENT}/protocol.json', f'{PARENT}/independent_evaluation/protocol.json',
          'planning/holdout_v1.json', 'planning/squad_preflight_v1.json', BBH_AUDIT)
SIZES = ('1.5b', '0.5b')
SEEDS = (42, 43, 44)
METHODS = ('base', 'sft', 'continued_sft', 'dpo')
DECODING = {'max_input_tokens': 2048, 'max_new_tokens': 32, 'do_sample': False}
BUILDER = partial(fixed_messages, bbh_prompt='examples')
BETA = 0.1
BATCH = 8
SFT_LR = 1e-4
CONT_LR = 1e-5
RESAMPLES = 5000


def write_json(path, value):
    #publish complete files only; an interrupted temporary file is not a completed stage
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with TemporaryDirectory(prefix='pending-', dir=path.parent) as temp:
        staging = Path(temp) / path.name
        with staging.open('w', encoding='utf-8', newline='\n') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(path)
        staging.replace(path)


def bbh_sensitivity_ids(bbh):
    audit = read_json(ROOT / BBH_AUDIT)
    templates = audit['templates']
    pilot_groups = {templates[qid] for qid in audit['pilot_ids']}
    if any(templates[row['id']] != sentence_group(row) for row in bbh):
        raise ValueError('BBH template audit differs from source rows')
    ids = [row['id'] for row in bbh if templates[row['id']] not in pilot_groups]
    if len(ids) != 98 or set(ids) != set(audit['sections']['new_templates']['ids']):
        raise ValueError('unexpected BBH template-disjoint subset')
    return ids


def settings(data_dir):
    manifest, preflight = check_sources(data_dir)
    parent = read_json(ROOT / PARENT / 'protocol.json')
    final = read_json(ROOT / PARENT / 'independent_evaluation/protocol.json')
    if final['test_ids'] != parent['fresh_test_ids'] or final['parent_protocol_sha256'] != digest(ROOT / PARENT / 'protocol.json'):
        raise ValueError('inconsistent parent registration')
    train = load_squad(data_dir / 'train-v2.0.json')
    roles = split_context_groups(train, seed=preflight['lora']['seed'])
    original = fixed_development(train, preflight)
    train_ids = parent['training_ids']['512']
    nested = parent['training_ids']['1024']
    if nested[:512] != train_ids or train_ids[:256] != [r['id'] for r in original['train']]:
        raise ValueError('parent training sets are not nested as expected')
    sft = rows_by_id(roles['train'], train_ids, 512, 'SFT')
    mining = rows_by_id(roles['train'], nested[512:], 512, 'preference mining')
    #exclude shared contexts between the initial sft and preference mining stages
    sft_groups = {r['group'] for r in sft}
    mining = [r for r in mining if r['group'] not in sft_groups]
    if not mining or len({r['should_abstain'] for r in mining}) != 2:
        raise ValueError('preference mining requires both answerability classes')
    pools = holdout_pools(data_dir, references=True)
    squad = rows_by_id(pools['squad'], final['test_ids'], 512, 'SQuAD evaluation')
    bbh = fixed_holdouts(pools, manifest, train)['ambiguity']
    article_map = {qa['id']: article['title'] for article in read_json(data_dir / 'dev-v2.0.json')['data']
                   for paragraph in article['paragraphs'] for qa in paragraph['qas']}
    squad = [{**r, 'article': article_map[r['id']]} for r in squad]
    test_groups = {r['group'] for r in squad}
    if test_groups != set(parent['fresh_test_groups']) or len(test_groups) != 256:
        raise ValueError('test passage groups differ from parent')
    if any(v != Counter({False: 1, True: 1}) for v in
           [Counter(r['should_abstain'] for r in squad if r['group'] == g) for g in test_groups]):
        raise ValueError('expected one question of each class per SQuAD passage')
    all_train_groups = {r['group'] for r in train}
    if test_groups & all_train_groups:
        raise ValueError('SQuAD train and test context overlap')
    information = {
        'protocol': PROTOCOL, 'code_sha256': {name: digest(ROOT / name) for name in FROZEN},
        'data_sha256': manifest['source_sha256'], 'models': read_json(ROOT / PROBE)['snapshots'],
        'sft_ids': [r['id'] for r in sft], 'mining_ids': [r['id'] for r in mining],
        'mining_excluded_shared_contexts': 512 - len(mining),
        'mining_class_counts': dict(Counter('unanswerable' if r['should_abstain'] else 'answerable' for r in mining)),
        'evaluation': {'squad': [r['id'] for r in squad], 'ambiguity': [r['id'] for r in bbh]},
        'bbh_sensitivity_ids': bbh_sensitivity_ids(bbh), 'generation_chunk_size': CHUNK,
        'decoding': DECODING, 'seeds': list(SEEDS), 'sizes': list(SIZES), 'methods': list(METHODS),
        'lora': {'rank': 8, 'alpha': 16, 'dropout': 0.05, 'target_modules': ['q_proj', 'v_proj']},
        'training': {'epochs': 1, 'batch': BATCH, 'sft_lr': SFT_LR, 'continuation_lr': CONT_LR,
                     'beta': BETA, 'weight_decay': 0.01, 'max_length': 2048,
                     'continuation_dropout': 0.0, 'gradient_checkpointing': True},
        'bootstrap': {'resamples': RESAMPLES, 'seed': 42},
        'evaluation_scope': 'reused SQuAD scaling and original BBH holdouts; exploratory extension',
    }
    return information, sft, mining, {'squad': squad, 'ambiguity': bbh}


def target_text(row):
    return 'ABSTAIN' if row['should_abstain'] else row['answers'][0]


def preference_pair(row, pred):
    if row['id'] != pred['id'] or row['should_abstain'] != pred['should_abstain']:
        raise ValueError('misaligned mining prediction')
    if not pred['valid']:
        return None
    if row['should_abstain'] and pred['accepted']:
        kind = 'unsupported_answer'
    elif not row['should_abstain'] and pred['abstained']:
        kind = 'unnecessary_abstention'
    else:
        #avoid treating plausible paraphrases or partial answers as negative preferences
        return None
    chosen, rejected = target_text(row), pred['raw'].strip()
    if not chosen or not rejected or chosen.casefold() == rejected.casefold():
        return None
    return {'id': row['id'], 'chosen': chosen, 'rejected': rejected, 'kind': kind}


def encode_completion(tokenizer, row, completion):
    prompt = tokenizer.apply_chat_template(build_messages(row, True), tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
    target_ids = tokenizer(completion, add_special_tokens=False)['input_ids'] + [tokenizer.eos_token_id]
    if not prompt_ids or len(target_ids) < 2 or len(prompt_ids) + len(target_ids) > 2048:
        raise ValueError(f'completion exceeds registered length or is empty: {row["id"]}')
    if any(t in tokenizer.all_special_ids for t in target_ids[:-1]):
        raise ValueError(f'special token in completion: {row["id"]}')
    return prompt_ids, target_ids


def completion_logprob(model, encoded):
    import torch
    import torch.nn.functional as F

    prompt, target = encoded
    #the final n input positions predict exactly the n completion tokens, including eos
    inputs = torch.tensor([prompt + target[:-1]], device=model.device, dtype=torch.long)
    labels = torch.tensor(target, device=model.device, dtype=torch.long)
    logits = model(input_ids=inputs, use_cache=False, logits_to_keep=len(target)).logits[0].float()
    if logits.shape[0] != len(target):
        raise ValueError('model returned an unexpected number of completion logits')
    return -F.cross_entropy(logits, labels, reduction='sum')


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=BETA):
    import torch.nn.functional as F

    return -F.logsigmoid(beta * ((chosen - rejected) - (ref_chosen - ref_rejected)))


def assert_trainable(model):
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not params or any('lora_' not in name for name, _ in params):
        raise ValueError('only LoRA parameters may train')
    return [p for _, p in params]


def optimize(model, items, *, seed, mode, lr):
    import torch

    torch.manual_seed(seed)
    random.seed(seed)
    started = time.monotonic()
    if model.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    params = assert_trainable(model)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    if mode != 'sft':
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        if model.config.attention_dropout != 0:
            raise ValueError('expected zero attention dropout in the pinned checkpoint')
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    losses, margins = [], []
    for start in range(0, len(order), BATCH):
        batch = order[start:start+BATCH]
        optimizer.zero_grad(set_to_none=True)
        batch_losses = []
        for i in batch:
            item = items[i]
            chosen = completion_logprob(model, item['chosen'])
            if mode == 'dpo':
                rejected = completion_logprob(model, item['rejected'])
                loss = dpo_loss(chosen, rejected, item['ref_chosen'], item['ref_rejected'])
                margins.append(float((chosen-rejected-item['ref_chosen']+item['ref_rejected']).detach()))
            else:
                loss = -chosen / len(item['chosen'][1])
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite training loss')
            (loss / len(batch)).backward()
            batch_losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(sum(batch_losses) / len(batch))
        if mode == 'dpo' and len(losses) == 1 and not math.isclose(losses[0], math.log(2), rel_tol=1e-3, abs_tol=1e-3):
            raise ValueError('initial DPO batch loss differs from log(2)')
        if len(losses) == 1 or len(losses) % 8 == 0:
            print(f'{mode} seed {seed}: update {len(losses)}/{math.ceil(len(items)/BATCH)}, loss={losses[-1]:.5f}', flush=True)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    return {'mode': mode, 'seed': seed, 'examples': len(items), 'optimizer_steps': len(losses),
            'learning_rate': lr, 'trainable_parameters': sum(p.numel() for p in params),
            'losses': losses, 'elapsed_seconds': time.monotonic() - started,
            'peak_cuda_mib': torch.cuda.max_memory_allocated() / 2**20 if model.device.type == 'cuda' else None,
            'mean_preupdate_reference_relative_margin': float(np.mean(margins)) if margins else None}


def snapshot_for(spec):
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repo_id=spec['id'], revision=spec['revision'],
                                  allow_patterns=list(spec['file_sha256'])))
    for filename, checksum in spec['file_sha256'].items():
        if digest(path / filename) != checksum:
            raise ValueError(f'pinned checkpoint file differs: {filename}')
    return path


def load_model(snapshot):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, torch_dtype=torch.float32,
                                                   low_cpu_mem_usage=True)
    return model.to('cuda').eval(), tokenizer


def cleanup():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def save_adapter(path, model, record, fingerprint):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='adapter-', dir=path.parent) as temp:
        bundle = Path(temp) / 'bundle'
        bundle.mkdir()
        model.save_pretrained(bundle / 'adapter', safe_serialization=True)
        hashes = {name: digest(bundle / 'adapter' / name) for name in ADAPTER_FILES}
        write_json(bundle / 'training.json', {**record, 'registration_sha256': fingerprint,
                                             'adapter_sha256': hashes})
        if path.exists():
            raise FileExistsError(path)
        bundle.rename(path)


def checked_adapter(path, fingerprint, mode, seed, examples, parent_hash=None, mining_hash=None):
    record = read_json(path / 'training.json')
    if (record['registration_sha256'] != fingerprint or record['mode'] != mode or record['seed'] != seed
            or record['examples'] != examples or record['learning_rate'] != (SFT_LR if mode == 'sft' else CONT_LR)
            or record['trainable_parameters'] <= 0 or record['optimizer_steps'] != math.ceil(examples / BATCH)
            or len(record['losses']) != record['optimizer_steps'] or not all(map(math.isfinite, record['losses']))
            or record['adapter_sha256'] != {n: digest(path / 'adapter' / n) for n in ADAPTER_FILES}
            or record.get('parent_adapter_sha256') != parent_hash or record.get('mining_sha256') != mining_hash):
        raise ValueError(f'adapter or training record differs: {path}')
    return record['adapter_sha256']


def collect_chunks(model, tokenizer, rows, prompt, folder, identity):
    folder.mkdir(parents=True, exist_ok=True)
    predictions = []
    for start in range(0, len(rows), CHUNK):
        subset = rows[start:start+CHUNK]
        path = folder / f'{start:05d}.json'
        if path.exists():
            record = read_json(path)
        else:
            record = {'identity': identity, 'prompt': prompt,
                      'predictions': generate_sample(model, tokenizer, subset, prompt, BUILDER, DECODING)}
            for row, pred in zip(subset, record['predictions'], strict=True):
                replay_row_with_prompt(row, pred, prompt)
            write_json(path, record)
        if record['identity'] != identity or record['prompt'] != prompt:
            raise ValueError('generation chunk provenance differs')
        for row, pred in zip(subset, record['predictions'], strict=True):
            replay_row_with_prompt(row, pred, prompt)
        predictions.extend(record['predictions'])
        print(prompt, len(predictions), '/', len(rows), flush=True)
    return predictions


def mining_diagnostics(predictions):
    counts = {label: Counter() for label in ('answerable', 'unanswerable')}
    for pred in predictions:
        label = 'unanswerable' if pred['should_abstain'] else 'answerable'
        kind = ('invalid' if not pred['valid'] else 'abstain' if pred['abstained'] else
                'correct_answer' if pred['correct'] else 'wrong_or_unsupported_answer')
        counts[label][kind] += 1
    return {label: dict(count) for label, count in counts.items()}


def mine_preferences(model, tokenizer, rows, folder, identity):
    import torch

    predictions = collect_chunks(model, tokenizer, rows, 'abstention', folder, identity)
    pairs = []
    for row, pred in zip(rows, predictions, strict=True):
        pair = preference_pair(row, pred)
        if pair is None:
            continue
        chosen = encode_completion(tokenizer, row, pair['chosen'])
        rejected = encode_completion(tokenizer, row, pair['rejected'])
        if chosen == rejected:
            raise ValueError('identical chosen and rejected token sequences')
        with torch.no_grad():
            pair['ref_chosen'] = float(completion_logprob(model, chosen))
            pair['ref_rejected'] = float(completion_logprob(model, rejected))
        if not all(math.isfinite(pair[key]) and pair[key] <= 0 for key in ('ref_chosen', 'ref_rejected')):
            raise ValueError('invalid reference log probability')
        pairs.append(pair)
    return predictions, pairs


def check_mining(path, rows, fingerprint, parent_hash):
    record = read_json(path)
    if record['registration_sha256'] != fingerprint or record['parent_adapter_sha256'] != parent_hash:
        raise ValueError('mining registration or SFT reference differs')
    expected = []
    for row, pred in zip(rows, record['predictions'], strict=True):
        replay_row(row, pred)
        pair = preference_pair(row, pred)
        if pair is not None:
            expected.append(pair)
    actual = record['pairs']
    if expected != [{k: p[k] for k in ('id', 'chosen', 'rejected', 'kind')} for p in actual]:
        raise ValueError('preference-pair construction differs on replay')
    if any(not math.isfinite(p[k]) or p[k] > 0 for p in actual for k in ('ref_chosen', 'ref_rejected')):
        raise ValueError('invalid stored reference log probability')
    if (record['pair_counts'] != dict(Counter(p['kind'] for p in actual))
            or record['diagnostics'] != mining_diagnostics(record['predictions'])):
        raise ValueError('preference counts differ')
    return actual


def train_run(root, spec, seed, sft_rows, mining_rows, fingerprint, mine_only=False):
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    root.mkdir(parents=True, exist_ok=True)
    snapshot = snapshot_for(spec)
    sft_path = root / 'sft'
    if not sft_path.exists():
        torch.manual_seed(seed)
        base, tokenizer = load_model(snapshot)
        model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16,
                                               lora_dropout=0.05, target_modules=['q_proj','v_proj'], bias='none'))
        items = [{'chosen': encode_completion(tokenizer, row, target_text(row))} for row in sft_rows]
        record = optimize(model, items, seed=seed, mode='sft', lr=SFT_LR)
        save_adapter(sft_path, model, record, fingerprint)
        del model, base, tokenizer, items
        cleanup()
    parent_hash = checked_adapter(sft_path, fingerprint, 'sft', seed, len(sft_rows))
    mining_path = root / 'mining.json'
    if not mining_path.exists():
        base, tokenizer = load_model(snapshot)
        model = PeftModel.from_pretrained(base, sft_path / 'adapter', local_files_only=True).eval()
        predictions, pairs = mine_preferences(model, tokenizer, mining_rows, root/'mining_chunks',
                                              {'registration': fingerprint, 'adapter': parent_hash})
        write_json(mining_path, {'registration_sha256': fingerprint, 'parent_adapter_sha256': parent_hash,
                                 'predictions': predictions, 'pairs': pairs,
                                 'diagnostics': mining_diagnostics(predictions),
                                 'pair_counts': dict(Counter(p['kind'] for p in pairs))})
        del model, base, tokenizer
        cleanup()
    pairs = check_mining(mining_path, mining_rows, fingerprint, parent_hash)
    print('Mined', len(pairs), dict(Counter(p['kind'] for p in pairs)), flush=True)
    if mine_only:
        return
    if not pairs or len({p['kind'] for p in pairs}) != 2:
        raise ValueError('mining lacks one or both preference types; retain the run and report the limitation')
    mining_hash = digest(mining_path)
    lookup = {row['id']: row for row in mining_rows}
    for mode in ('continued_sft', 'dpo'):
        path = root / mode
        if not path.exists():
            base, tokenizer = load_model(snapshot)
            model = PeftModel.from_pretrained(base, sft_path / 'adapter', local_files_only=True, is_trainable=True)
            items = [{**pair, 'chosen': encode_completion(tokenizer, lookup[pair['id']], pair['chosen']),
                      'rejected': encode_completion(tokenizer, lookup[pair['id']], pair['rejected'])} for pair in pairs]
            with torch.no_grad():
                first = items[0]
                for side in ('chosen', 'rejected'):
                    current = float(completion_logprob(model.eval(), first[side]))
                    if not math.isclose(current, first['ref_'+side], rel_tol=1e-5, abs_tol=1e-3):
                        raise ValueError('initial continuation model differs from cached SFT reference')
            record = optimize(model, items, seed=seed, mode=mode, lr=CONT_LR)
            save_adapter(path, model, {**record, 'parent_adapter_sha256': parent_hash,
                                       'mining_sha256': mining_hash}, fingerprint)
            del model, base, tokenizer, items
            cleanup()
        checked_adapter(path, fingerprint, mode, seed, len(pairs), parent_hash, mining_hash)


def checked_run(root, sft_rows, mining_rows, fingerprint, seed):
    parent = checked_adapter(root / 'sft', fingerprint, 'sft', seed, len(sft_rows))
    mining = root / 'mining.json'
    pairs = check_mining(mining, mining_rows, fingerprint, parent)
    if not pairs or len({p['kind'] for p in pairs}) != 2:
        raise ValueError('missing preference type')
    return {'sft': parent, **{mode: checked_adapter(root / mode, fingerprint, mode, seed, len(pairs), parent, digest(mining))
                             for mode in ('continued_sft', 'dpo')}}


def evaluate_model(path, snapshot, datasets, fingerprint, method, adapter=None, hashes=None):
    from peft import PeftModel

    if path.exists():
        return
    base, tokenizer = load_model(snapshot)
    model = base if adapter is None else PeftModel.from_pretrained(base, adapter, local_files_only=True).eval()
    records = {}
    for name, rows in datasets.items():
        records[name] = {}
        for prompt in ('abstention', 'forced') if name == 'squad' else ('abstention',):
            records[name][prompt] = collect_chunks(model, tokenizer, rows, prompt,
                                                   path.with_suffix('') / name / prompt,
                                                   {'registration': fingerprint, 'adapter': hashes, 'method': method})
            print(method, name, prompt, len(rows), flush=True)
    write_json(path, {'method': method, 'registration_sha256': fingerprint, 'adapter_sha256': hashes,
                      'records': records})
    del model, base, tokenizer
    cleanup()


def metrics(records):
    result = sample_metrics(records)
    count = result['questions'] - result['should_abstain']
    result['answerable_accuracy'] = result['correct_answers'] / count if count else None
    result['balanced_score'] = (result['answerable_accuracy'] + result['abstention_recall']) / 2
    return result


def curve(records):
    eligible = [r for r in records if r['accepted']]
    if not eligible:
        return {'eligible': 0, 'total': len(records), 'eligible_fraction': 0.0, 'aurc_conditional': None,
                'coverage': [], 'risk': [], 'threshold': []}
    rc = risk_coverage([r['correct'] for r in eligible], [r['confidence'] for r in eligible])
    fraction = len(eligible)/len(records)
    return {'eligible': len(eligible), 'total': len(records), 'eligible_fraction': fraction,
            'aurc_conditional': rc['aurc'], 'coverage': (rc['coverage']*fraction).tolist(),
            'risk': rc['risk'].tolist(), 'threshold': rc['threshold'].tolist()}


def matched_coverage(curves):
    results = {}
    for baseline in ('base', 'sft', 'continued_sft'):
        a, b = curves.get('dpo'), curves.get(baseline)
        if not a or not b or not a['eligible'] or not b['eligible']:
            results[baseline] = []
            continue
        if a['total'] != b['total']:
            raise ValueError('coverage denominators differ')
        total = a['total']
        aa = {round(c*total): r for c,r in zip(a['coverage'], a['risk'], strict=True)}
        bb = {round(c*total): r for c,r in zip(b['coverage'], b['risk'], strict=True)}
        results[baseline] = [{'answered': k, 'coverage': k/total, 'dpo_risk': aa[k],
                              'baseline_risk': bb[k], 'risk_difference': aa[k]-bb[k]}
                             for k in sorted(aa.keys() & bb.keys())]
    return results


def common_curves(records_by_method):
    #compare rankings on the same ids while allowing models to generate different answers
    common = set.intersection(*[{r['id'] for r in records if r['accepted']} for records in records_by_method.values()])
    curves = {name: curve([r for r in records if r['id'] in common]) if common else None
              for name, records in records_by_method.items()}
    return {'common_eligible': len(common), 'total': len(next(iter(records_by_method.values()))), 'curves': curves,
            'matched_coverage': matched_coverage(curves)}


def read_eval(path, method, datasets, fingerprint, hashes):
    record = read_json(path)
    if (record['method'] != method or record['registration_sha256'] != fingerprint
            or record['adapter_sha256'] != hashes or set(record['records']) != set(datasets)):
        raise ValueError('invalid evaluation record')
    for name, rows in datasets.items():
        prompts = ('abstention', 'forced') if name == 'squad' else ('abstention',)
        if set(record['records'][name]) != set(prompts):
            raise ValueError('evaluation prompts differ from registration')
        for prompt in prompts:
            for row, pred in zip(rows, record['records'][name][prompt], strict=True):
                replay_row_with_prompt(row, pred, prompt)
    return record['records']


def replay_row_with_prompt(row, pred, prompt):
    from abstention_core import parse_response
    from abstention_fixed import score_prediction

    if prompt == 'abstention':
        replay_row(row, pred)
        return
    scores = pred['token_logprobs']
    if (pred['id'] != row['id'] or len(scores) != len(pred['token_ids'])
            or any(not math.isfinite(s) or s > 0 for s in scores)):
        raise ValueError('invalid forced prediction token scores')
    confidence = math.exp(sum(scores)/len(scores)) if scores else 0.0
    if (not math.isclose(confidence, pred['confidence'], rel_tol=1e-12)
            or score_prediction(row, {**pred, **parse_response(pred['raw'])}, prompt) != pred):
        raise ValueError('forced prediction scoring differs')


def outcomes(records):
    return np.array([int(r['correct'] or (r['valid'] and not r['accepted'] and r['should_abstain'])) for r in records], dtype=float)


def paired_intervals(rows, methods, comparisons, *, group_field):
    labels = np.array([r['should_abstain'] for r in rows], dtype=bool)
    groups = [r[group_field] for r in rows]
    values = {name: np.mean([outcomes(pred) for pred in records], axis=0) for name, records in methods.items()}
    values['always_abstain'] = labels.astype(float)

    def balanced(vector, idx):
        selected = labels[idx]
        if not selected.any() or selected.all():
            return None
        return float((vector[idx][selected].mean()+vector[idx][~selected].mean())/2)

    deltas = {f'{a}_minus_{b}': values[a]-values[b] for a,b in comparisons}
    draws = {name: [] for name in deltas}
    for idx in group_resamples(groups, RESAMPLES, 42):
        for name, vector in deltas.items():
            draws[name].append(balanced(vector, idx))
    all_idx = np.arange(len(rows))
    return {name: interval_summary(balanced(vector, all_idx), draws[name], 0.95) for name,vector in deltas.items()}


def summarize(root, size, seeds, datasets, sft_rows, mining_rows, fingerprint):
    base = read_eval(root / size / 'base.json', 'base', datasets, fingerprint, None)
    all_records = {'base': [base], **{mode: [] for mode in METHODS[1:]}}
    metrics_rows, curves, training_runs = [], {}, {}
    source_hashes = {f'{size}/base.json': digest(root / size / 'base.json')}
    for name, records in base.items():
        metrics_rows.append({'model': size, 'seed': None, 'method': 'base', 'dataset': name,
                             **metrics(records['abstention'])})
    curves['base'] = curve(base['squad']['forced'])
    for seed in seeds:
        run = root / size / f'seed-{seed}'
        hashes = checked_run(run, sft_rows, mining_rows, fingerprint, seed)
        mining = read_json(run / 'mining.json')
        training_runs[str(seed)] = {'pair_counts': mining['pair_counts'], 'pairs': len(mining['pairs']),
                                    'diagnostics': mining['diagnostics'],
                                    'training': {mode: read_json(run / mode / 'training.json') for mode in METHODS[1:]}}
        for path in [run / 'mining.json', *[run / mode / 'training.json' for mode in METHODS[1:]],
                     *[run / f'{mode}.json' for mode in METHODS[1:]]]:
            source_hashes[path.relative_to(root).as_posix()] = digest(path)
        per_seed = {'base': base['squad']['forced']}
        for mode in METHODS[1:]:
            record = read_eval(run / f'{mode}.json', mode, datasets, fingerprint, hashes[mode])
            all_records[mode].append(record)
            for name, predictions in record.items():
                metrics_rows.append({'model': size, 'seed': seed, 'method': mode, 'dataset': name,
                                     **metrics(predictions['abstention'])})
            per_seed[mode] = record['squad']['forced']
        individual = {mode: curve(records) for mode, records in per_seed.items()}
        curves[str(seed)] = {'individual': individual, 'matched_coverage': matched_coverage(individual),
                             'common': common_curves(per_seed)}
    sensitivity = set(bbh_sensitivity_ids(datasets['ambiguity']))
    datasets = {**datasets, 'ambiguity_template_disjoint': [r for r in datasets['ambiguity'] if r['id'] in sensitivity]}
    for mode, runs in all_records.items():
        for index, record in enumerate(runs):
            subset = [r for r in record['ambiguity']['abstention'] if r['id'] in sensitivity]
            record['ambiguity_template_disjoint'] = {'abstention': subset}
            metrics_rows.append({'model': size, 'seed': None if mode == 'base' else seeds[index],
                                 'method': mode, 'dataset': 'ambiguity_template_disjoint', **metrics(subset)})
    comparisons = [('dpo','always_abstain'), ('dpo','sft'), ('dpo','continued_sft'),
                   ('sft','base'), ('dpo','base')]
    intervals = {}
    for dataset, rows in datasets.items():
        methods = {mode: [r[dataset]['abstention'] for r in runs] for mode,runs in all_records.items()}
        group_rows = rows if dataset == 'squad' else [{**r, 'template': sentence_group(r)} for r in rows]
        intervals[dataset] = {'primary_groups': 'context' if dataset == 'squad' else 'sentence template',
                              'balanced_score': paired_intervals(group_rows, methods, comparisons,
                                                                 group_field='group' if dataset == 'squad' else 'template')}
        if dataset == 'squad':
            intervals[dataset]['article_sensitivity'] = paired_intervals(rows, methods, comparisons, group_field='article')
    aggregate = []
    fields = ('balanced_score', 'answerable_accuracy', 'unsupported_answer_rate', 'coverage',
              'selective_risk', 'invalid_output_rate', 'abstention_recall', 'system_accuracy')
    for dataset in datasets:
        for mode in METHODS:
            entries = [r for r in metrics_rows if r['dataset'] == dataset and r['method'] == mode]
            item = {'model': size, 'dataset': dataset, 'method': mode, 'runs': len(entries)}
            for field in fields:
                vals = [r[field] for r in entries if r[field] is not None]
                item[field+'_mean'] = float(np.mean(vals)) if vals else None
                item[field+'_sd'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
                item[field+'_defined'] = len(vals)
            aggregate.append(item)
    return {'model': size, 'seeds': list(seeds), 'registration_sha256': fingerprint,
            'metrics': metrics_rows, 'aggregate': aggregate, 'training_runs': training_runs,
            'source_sha256': source_hashes, 'balanced_score_intervals': intervals, 'risk_coverage': curves,
            'scope': 'exploratory reused holdouts; intervals condition on the trained adapters'}


def preflight(root, spec, sft, mining, datasets, fingerprint):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    snapshot = snapshot_for(spec)
    torch.manual_seed(42)
    base, tokenizer = load_model(snapshot)
    model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16,
                                          lora_dropout=0.05, target_modules=['q_proj','v_proj'], bias='none'))
    encoded = [encode_completion(tokenizer, row, target_text(row)) for row in sft+mining]
    prompt_lengths = {}
    for name, rows in {**datasets, 'mining': mining}.items():
        for prompt in ('abstention', 'forced') if name == 'squad' else ('abstention',):
            lengths = [len(tokenizer(tokenizer.apply_chat_template(BUILDER(row, prompt == 'abstention'),
                           tokenize=False, add_generation_prompt=True), add_special_tokens=False)['input_ids']) for row in rows]
            maximum = max(lengths)
            prompt_lengths[f'{name}/{prompt}'] = maximum
            if maximum > DECODING['max_input_tokens']:
                raise ValueError('registered prompt exceeds input budget')
    longest = max(encoded, key=lambda x: sum(map(len, x)))
    sft_test = optimize(model, [{'chosen': longest}], seed=42, mode='sft', lr=SFT_LR)
    #synthetic engineering pair only; never saved or used as research training data
    prompt = max((x[0] for x in encoded), key=len)
    token = tokenizer(' test', add_special_tokens=False)['input_ids'][0]
    alt = tokenizer(' answer', add_special_tokens=False)['input_ids'][0]
    if token == alt or token in tokenizer.all_special_ids or alt in tokenizer.all_special_ids:
        raise ValueError('invalid synthetic smoke tokens')
    n = min(32, 2048-len(prompt)-1)
    if n < 1:
        raise ValueError('no generation budget for synthetic smoke pair')
    chosen = (prompt, [token]*n+[tokenizer.eos_token_id])
    rejected = (prompt, [alt]*n+[tokenizer.eos_token_id])
    with torch.no_grad():
        ref_chosen = float(completion_logprob(model.eval(), chosen))
        ref_rejected = float(completion_logprob(model, rejected))
    dpo_test = optimize(model, [{'chosen': chosen, 'rejected': rejected, 'ref_chosen': ref_chosen,
                                'ref_rejected': ref_rejected}], seed=42, mode='dpo', lr=CONT_LR)
    if not math.isclose(dpo_test['losses'][0], math.log(2), rel_tol=1e-3, abs_tol=1e-3):
        raise ValueError('initial DPO loss differs from log(2)')
    prediction = generate_sample(model, tokenizer, mining[:1], 'abstention', BUILDER, DECODING)[0]
    replay_row(mining[0], prediction)
    record = {'registration_sha256': fingerprint, 'model': spec['id'], 'scope': 'engineering only; adapter discarded',
              'prompt_max_tokens': prompt_lengths, 'train_max_tokens': sum(map(len, longest)),
              'sft': sft_test, 'dpo': dpo_test, 'cuda_total_mib': torch.cuda.get_device_properties(0).total_memory/2**20}
    write_json(root/'preflight.json', record)
    print(record, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare','preflight','train','evaluate','summarize','verify'))
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--model', choices=SIZES, default='1.5b')
    parser.add_argument('--seed', type=int, choices=SEEDS, default=42)
    parser.add_argument('--mine-only', action='store_true', help='train initial SFT and mine pairs, without continuation')
    parser.add_argument('--pilot', action='store_true', help='evaluate seed 42 only; exploratory, not a three-seed claim')
    args = parser.parse_args()
    if args.mine_only and args.stage != 'train':
        parser.error('--mine-only requires train')
    info, sft, mining, datasets = settings(args.data_dir)
    root = args.run_dir
    if args.stage == 'prepare':
        root.mkdir(parents=True, exist_ok=False)
        write_json(root/'registration.json', {**info, 'registered_at_utc': utc_now()})
        print('Registered SFT', len(sft), 'mining', len(mining), 'evaluation', {k:len(v) for k,v in datasets.items()}, flush=True)
        return
    reg_path = root/'registration.json'
    registration = read_json(reg_path)
    if any(registration.get(key) != value for key,value in info.items()):
        raise ValueError('registered data, code or protocol changed')
    fingerprint = digest(reg_path)
    if args.stage in ('preflight', 'train', 'evaluate'):
        env = runtime('cuda')
        if env['packages']['transformers'] != '4.51.3' or env['packages']['peft'] != '0.15.2':
            raise ValueError('use the pinned Transformers and PEFT versions')
        env_path = root/'environment.json'
        if not env_path.exists():
            write_json(env_path, env)
        elif read_json(env_path) != env:
            raise ValueError('runtime differs; use the registered environment or create a new run')
    spec = info['models'][args.model]
    model_root = root/args.model
    if args.stage == 'preflight':
        if not (model_root/'preflight.json').exists():
            preflight(model_root, spec, sft, mining, datasets, fingerprint)
        else:
            if read_json(model_root/'preflight.json')['registration_sha256'] != fingerprint:
                raise ValueError('preflight registration differs')
            print('Preflight already passed', model_root, flush=True)
        return
    if args.stage == 'train':
        if read_json(model_root/'preflight.json')['registration_sha256'] != fingerprint:
            raise ValueError('run the registered model preflight before training')
        train_run(model_root/f'seed-{args.seed}', spec, args.seed, sft, mining, fingerprint, mine_only=args.mine_only)
    else:
        seeds = (42,) if args.pilot else SEEDS
        if args.stage == 'evaluate':
            all_hashes = {seed: checked_run(model_root/f'seed-{seed}', sft, mining, fingerprint, seed) for seed in seeds}
            snapshot = snapshot_for(spec)
            evaluate_model(model_root/'base.json', snapshot, datasets, fingerprint, 'base')
            for seed in seeds:
                run = model_root/f'seed-{seed}'
                for mode in METHODS[1:]:
                    evaluate_model(run/f'{mode}.json', snapshot, datasets, fingerprint, mode,
                                   run/mode/'adapter', all_hashes[seed][mode])
        else:
            summary = summarize(root, args.model, seeds, datasets, sft, mining, fingerprint)
            path = model_root/('summary_pilot.json' if args.pilot else 'summary.json')
            if args.stage == 'verify':
                if read_json(path) != summary:
                    raise ValueError('summary differs on replay')
                print('Verified', path, flush=True)
            else:
                if path.exists():
                    if read_json(path) != summary:
                        raise ValueError('existing summary differs on replay')
                else:
                    write_json(path, summary)
                for csv_path, rows in [(path.with_suffix('.csv'), summary['metrics']),
                                       (path.with_name(path.stem+'_aggregate.csv'), summary['aggregate'])]:
                    with TemporaryDirectory(prefix='csv-', dir=csv_path.parent) as temp:
                        candidate = Path(temp)/csv_path.name
                        with candidate.open('w', newline='', encoding='utf-8') as stream:
                            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                            writer.writeheader()
                            writer.writerows(rows)
                        if csv_path.exists() and csv_path.read_bytes() != candidate.read_bytes():
                            raise ValueError('existing summary CSV differs')
                        if not csv_path.exists():
                            candidate.replace(csv_path)
                print('Saved', path, flush=True)


if __name__ == '__main__':
    main()
