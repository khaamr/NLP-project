"""Run a small, explicitly limited real-data comparison."""

import argparse
import json
import sys
import time
from pathlib import Path
from datetime import datetime,timezone

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from abstention_core import load_squad,load_bbh_disambiguation,split_context_groups
from abstention_models import load_local_model,train_lora
from abstention_experiments import eligible_sample,run_comparison


def default_output_path():
    timestamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    return root/'results/runs'/f'comparison-{timestamp}.json'


def save_result(result,path):
    path=Path(path)
    content=json.dumps(result,indent=2,allow_nan=False)+'\n'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:
        stream.write(content)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-dir',required=True,type=Path)
    parser.add_argument('--model-path',default='Qwen/Qwen2.5-0.5B-Instruct')
    parser.add_argument('--per-split',type=int,default=64)
    parser.add_argument('--training-examples',type=int,default=256)
    parser.add_argument('--input-tokens',type=int,default=2048)
    parser.add_argument('--lora',action='store_true')
    parser.add_argument('--output',type=Path,help='new output file; existing files are never overwritten')
    args=parser.parse_args()
    output=args.output if args.output is not None else default_output_path()
    if output.exists():
        parser.error(f'output already exists: {output}')
    if min(args.per_split,args.training_examples,args.input_tokens) < 1:
        parser.error('sample counts and token budget must be positive')
    import torch
    torch.set_num_threads(2)
    start=time.monotonic()
    train=load_squad(args.data_dir/'train-v2.0.json')
    final=load_squad(args.data_dir/'dev-v2.0.json')
    ambiguity=load_bbh_disambiguation(args.data_dir/'disambiguation_qa.json')
    partitions=split_context_groups(train)
    pilot=json.loads((root/'results/engineering_pilot.json').read_text())
    used_ids=set(pilot['evaluation_ids']['squad2']+pilot['evaluation_ids']['bbh'])
    used_groups={r['group'] for r in final+ambiguity if r['id'] in used_ids}
    final=[r for r in final if r['group'] not in used_groups]
    ambiguity=[r for r in ambiguity if r['group'] not in used_groups]
    revision='7ae557604adf67be50417f59c2c2f167def9a775'
    model,tokenizer=load_local_model(args.model_path,revision)
    subsets={}
    manifests={}
    for name,rows in {**partitions,'squad':final,'ambiguity':ambiguity}.items():
        cap=args.training_examples if name=='train' else args.per_split
        subsets[name],manifests[name]=eligible_sample(rows,tokenizer,cap,42,args.input_tokens,training=name=='train')
    development={name:subsets[name] for name in ['tune','calibrate','policy']}
    result={'purpose':'small exploratory comparison, not full benchmark evaluation',
            'model':'Qwen/Qwen2.5-0.5B-Instruct','revision':revision,'seed':42,
            'max_input_tokens':args.input_tokens,'max_new_tokens':32,'manifests':manifests,
            'excluded_engineering_context_groups':sorted(used_groups),
            'limitations':['one seed','small length-eligible convenience samples','single model size',
                          'single abstentionbench scenario','hyperparameters not optimized',
                          'empirical threshold risk is not a population guarantee']}
    for name in ['squad','ambiguity']:
        result['base_'+name]=run_comparison(model,tokenizer,development,subsets[name],args.input_tokens)
        print('completed base:',name,flush=True)
    if args.lora:
        model,record=train_lora(model,tokenizer,subsets['train'],rank=8,learning_rate=.0001,
                                epochs=1,accumulation_steps=8,max_length=args.input_tokens)
        result['training']=record
        for name in ['squad','ambiguity']:
            result['lora_'+name]=run_comparison(model,tokenizer,development,subsets[name],args.input_tokens)
            print('completed lora:',name,flush=True)
    result['elapsed_seconds']=time.monotonic()-start
    save_result(result,output)
    print('saved:',output,flush=True)


if __name__=='__main__':
    main()
