"""Run a development-fitted abstention policy on a frozen evaluation set."""

import random

import numpy as np

from abstention_core import (
    candidate_correct, confidence_features, decision_metrics, fit_adaptive_correctness,
    fit_temperature, temperature_scale, choose_threshold, risk_coverage, brier_score,
    reliability_bins,
)
from abstention_models import predict_rows


def eligible_sample(rows,tokenizer,limit=64,seed=42,max_input_tokens=2048,training=False):
    from abstention_models import build_messages, encode_training_example
    if not isinstance(limit,int) or limit < 1 or max_input_tokens < 1:
        raise ValueError('use a positive sample limit and token budget')
    order=list(rows)
    random.Random(seed).shuffle(order)
    selected=[]
    excluded=0
    for row in order:
        if training:
            try:
                encode_training_example(tokenizer,row,max_length=max_input_tokens)
            except ValueError:
                excluded+=1
                continue
        else:
            lengths=[]
            for allow_abstention in [False,True]:
                text=tokenizer.apply_chat_template(build_messages(row,allow_abstention),tokenize=False,add_generation_prompt=True)
                lengths.append(len(tokenizer(text,add_special_tokens=False)['input_ids']))
            if max(lengths) > max_input_tokens:
                excluded+=1
                continue
        selected.append(row)
        if len(selected) >= limit:
            break
    if not selected:
        raise ValueError('not enough eligible examples')
    return selected, {'selected_ids':[r['id'] for r in selected],
                      'overlength_before_sample_complete':excluded,'limit':limit,'seed':seed,
                      'max_input_tokens':max_input_tokens,
                      'length_scope':'prompt plus target and end token' if training else 'both inference prompts'}


def run_comparison(model,tokenizer,development,evaluation,max_input_tokens=2048,max_new_tokens=32):
    required={'tune','calibrate','policy'}
    if set(development) != required:
        raise ValueError('supply tune, calibrate and policy partitions')
    sets={**development,'evaluation':evaluation}
    groups={name:{r['group'] for r in rows} for name,rows in sets.items()}
    for a in groups:
        for b in groups:
            if a != b and groups[a]&groups[b]:
                raise ValueError('context leakage across partitions')
    predictions={name:predict_rows(model,tokenizer,rows,False,max_input_tokens,max_new_tokens)
                 for name,rows in sets.items()}
    prompt_predictions=predict_rows(model,tokenizer,evaluation,True,max_input_tokens,max_new_tokens)
    correct={name:np.asarray([candidate_correct(r,p['answer'],p['valid']) for r,p in zip(rows,predictions[name])])
             for name,rows in sets.items()}
    scores={name:np.asarray([p['confidence'] for p in predictions[name]]) for name in sets}
    policies={}
    targets=[r['should_abstain'] for r in evaluation]
    forced_accept=np.asarray([p['valid'] and not p['abstained'] for p in predictions['evaluation']])
    validity=[p['valid'] for p in predictions['evaluation']]
    policies['forced_prompt']=decision_metrics(correct['evaluation'],forced_accept,targets,validity)
    prompt_y=[candidate_correct(r,p['answer'],p['valid']) for r,p in zip(evaluation,prompt_predictions)]
    policies['abstention_prompt']=decision_metrics(prompt_y,[p['valid'] and not p['abstained'] for p in prompt_predictions],targets,[p['valid'] for p in prompt_predictions])
    calibration={}
    evaluation_scores={}
    for name,method_scores in [('confidence',scores)]:
        temperature=fit_temperature(correct['calibrate'],method_scores['calibrate'])
        calibrated={key:temperature_scale(value,temperature) for key,value in method_scores.items()}
        evaluation_scores[name]=calibrated['evaluation'].tolist()
        threshold=choose_threshold(correct['policy'],calibrated['policy'],target_risk=.1,minimum_answered=5)
        accepted=(calibrated['evaluation'] >= threshold)&forced_accept
        policies[name]=decision_metrics(correct['evaluation'],accepted,targets,validity)
        calibration[name]={'temperature':temperature,'threshold':threshold if np.isfinite(threshold) else None,
                           'threshold_none_means':'abstain on every example',
                           'brier':brier_score(correct['evaluation'],calibrated['evaluation']),
                           'ece':reliability_bins(correct['evaluation'],calibrated['evaluation'])[1],
                           'aurc':risk_coverage(correct['evaluation'],calibrated['evaluation'])['aurc']}
    try:
        adaptive=fit_adaptive_correctness(development['tune'],predictions['tune'])
    except ValueError as error:
        calibration['adaptive']={'status':'unavailable','reason':str(error)}
    else:
        adaptive_scores={name:adaptive.predict_proba(confidence_features(rows,predictions[name]))[:,1] for name,rows in sets.items()}
        temperature=fit_temperature(correct['calibrate'],adaptive_scores['calibrate'])
        p={k:temperature_scale(v,temperature) for k,v in adaptive_scores.items()}
        evaluation_scores['adaptive']=p['evaluation'].tolist()
        threshold=choose_threshold(correct['policy'],p['policy'],.1,5)
        policies['adaptive']=decision_metrics(correct['evaluation'],(p['evaluation']>=threshold)&forced_accept,targets,validity)
        calibration['adaptive']={'temperature':temperature,'threshold':threshold if np.isfinite(threshold) else None,
                                 'brier':brier_score(correct['evaluation'],p['evaluation']),
                                 'aurc':risk_coverage(correct['evaluation'],p['evaluation'])['aurc']}
    return {'policies':policies,'calibration':calibration,'predictions':predictions,
            'prompt_predictions':prompt_predictions,'evaluation_ids':[r['id'] for r in evaluation],
            'evaluation_correct':correct['evaluation'].astype(int).tolist(),
            'evaluation_should_abstain':list(map(bool,targets)),
            'evaluation_confidence':evaluation_scores,
            'caveat':'threshold risk is empirical development risk, not a population guarantee'}
