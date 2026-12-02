"""Optional local LLM generation and supervised LoRA training."""

import json
import math
from pathlib import Path

from abstention_core import parse_response


def build_messages(row, allow_abstention=False):
    if row['dataset'].startswith('abstentionbench/'):
        instruction = 'choose the correct option. return only (A) or (B).'
        if allow_abstention:
            instruction += ' if the referent cannot be resolved, return only ABSTAIN.'
    else:
        instruction = 'use only the context. return only the shortest answer span.'
        instruction += (' if the context does not support an answer, return only ABSTAIN.'
                        if allow_abstention else ' provide your best answer; do not abstain.')
    return [{'role':'system','content':instruction},
            {'role':'user','content':f"context:\n{row['context']}\nquestion:\n{row['question']}"}]


def load_local_model(model_id, revision, device='cpu'):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if not revision or revision == 'main':
        raise ValueError('freeze a model commit revision')
    tokenizer = AutoTokenizer.from_pretrained(model_id,revision=revision)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id,revision=revision,torch_dtype=torch.float32)
    model.to(device).eval()
    return model, tokenizer


def predict_rows(model, tokenizer, rows, allow_abstention=False, max_input_tokens=2048, max_new_tokens=32,
                 *, messages_builder=build_messages, record_token_scores=False):
    import torch
    results = []
    model.eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    for row in rows:
        text = tokenizer.apply_chat_template(messages_builder(row,allow_abstention),tokenize=False,add_generation_prompt=True)
        inputs = tokenizer(text,return_tensors='pt',add_special_tokens=False)
        if inputs['input_ids'].shape[1] > max_input_tokens:
            #do not truncate away evidence and silently change the task
            raise ValueError(f"input exceeds declared budget: {row['id']}")
        inputs = {k:v.to(model.device) for k,v in inputs.items()}
        prompt_length = inputs['input_ids'].shape[1]
        with torch.inference_mode():
            generated = model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False,
                                       temperature=None,top_p=None,top_k=None,
                                       return_dict_in_generate=True,output_scores=True,
                                       pad_token_id=tokenizer.pad_token_id)
        tokens = generated.sequences[0,prompt_length:]
        logprobs = []
        for step, token in enumerate(tokens):
            if int(token) in eos_ids:
                break
            logprobs.append(float(torch.log_softmax(generated.scores[step][0],dim=-1)[token]))
        raw = tokenizer.decode(tokens,skip_special_tokens=True)
        parsed = parse_response(raw)
        hit_limit = len(tokens) >= max_new_tokens and int(tokens[-1]) not in eos_ids
        parsed.update(id=row['id'],raw=raw,confidence=math.exp(sum(logprobs)/len(logprobs)) if logprobs else 0.0,
                      generated_tokens=len(tokens), hit_token_limit=hit_limit)
        if parsed['hit_token_limit']:
            parsed['valid'] = False
        if record_token_scores:
            parsed.update(input_tokens=prompt_length, token_ids=tokens[:len(logprobs)].tolist(),
                          token_logprobs=logprobs)
        results.append(parsed)
    return results


def encode_training_example(tokenizer,row,max_length=2048):
    prompt = tokenizer.apply_chat_template(build_messages(row,True),tokenize=False,add_generation_prompt=True)
    prompt_ids = tokenizer(prompt,add_special_tokens=False)['input_ids']
    target = 'ABSTAIN' if row['should_abstain'] else row['answers'][0]
    target_ids = tokenizer(target,add_special_tokens=False)['input_ids'] + [tokenizer.eos_token_id]
    if len(prompt_ids)+len(target_ids) > max_length:
        raise ValueError('training example exceeds length budget')
    return {'input_ids':prompt_ids+target_ids,'attention_mask':[1]*(len(prompt_ids)+len(target_ids)),
            'labels':[-100]*len(prompt_ids)+target_ids}


def train_lora(model,tokenizer,rows,rank=8,learning_rate=1e-4,epochs=1,
               accumulation_steps=8,max_length=2048,max_steps=None,seed=42):
    import random
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    if rank < 1 or accumulation_steps < 1 or epochs < 1 or learning_rate <= 0:
        raise ValueError('invalid training setting')
    torch.manual_seed(seed)
    random.seed(seed)
    model = get_peft_model(model,LoraConfig(task_type=TaskType.CAUSAL_LM,r=rank,lora_alpha=2*rank,
                                          lora_dropout=.05,target_modules=['q_proj','v_proj'],bias='none'))
    trainable = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if not trainable or any('lora_' not in n for n,p in trainable):
        raise AssertionError('only lora parameters may train')
    encoded = [encode_training_example(tokenizer,r,max_length) for r in rows]
    if not encoded:
        raise ValueError('empty training set')
    optimizer = torch.optim.AdamW([p for _,p in trainable],lr=learning_rate,weight_decay=.01)
    model.train()
    losses, updates = [], 0
    old_cache = model.config.use_cache
    model.config.use_cache = False
    for epoch in range(epochs):
        order = list(range(len(encoded)))
        random.Random(seed+epoch).shuffle(order)
        for start in range(0,len(order),accumulation_steps):
            batch = order[start:start+accumulation_steps]
            optimizer.zero_grad()
            batch_losses = []
            for i in batch:
                inputs = {k:torch.tensor([v],device=model.device) for k,v in encoded[i].items()}
                loss = model(**inputs).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite training loss')
                (loss/len(batch)).backward()
                batch_losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_([p for _,p in trainable],1.0)
            optimizer.step()
            losses.append(sum(batch_losses)/len(batch_losses))
            updates += 1
            if max_steps is not None and updates >= max_steps:
                break
        if max_steps is not None and updates >= max_steps:
            break
    model.config.use_cache = old_cache
    model.eval()
    return model, {'losses':losses,'optimizer_steps':updates,
                   'trainable_parameters':sum(p.numel() for _,p in trainable),
                   'total_parameters':sum(p.numel() for p in model.parameters()),'seed':seed,
                   'rank':rank,'alpha':2*rank,'learning_rate':learning_rate,
                   'effective_batch_examples':accumulation_steps}
