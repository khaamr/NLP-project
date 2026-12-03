"""A disclosed, post-pilot sensitivity check on sixteen complete math problems."""

import re

from abstention_benchmark_extensions import NUMERIC, numeric_value


LIMIT = {'input': 2048, 'output': 512}
SYSTEM = ('Solve the math problem. You may show the calculations needed to reach the answer. '
          'End your response with a line containing #### followed by the final numeric answer. '
          'Give one answer, without units on that final line.')


def score_control(row, prediction):
    raw = prediction['raw']
    reason, method, value = None, None, None
    if raw is None:
        reason = 'input_limit'
    elif prediction['hit_token_limit']:
        reason = 'generation_limit'
    else:
        payload = raw.strip()
        if '####' in payload:
            payload = payload.rsplit('####', 1)[1].strip()
            method = 'final_marker'
        else:
            boxes = re.findall(r'\\boxed\{([^{}]*)\}', payload)
            if boxes:
                payload, method = boxes[-1], 'last_box'
        if re.search(r'\bABSTAIN\b', payload, flags=re.I):
            reason = 'refusal'
        else:
            value = numeric_value(payload.replace('$', '').replace('%', '').strip())
            if value is not None:
                method = method or 'whole_response'
            else:
                numbers = NUMERIC.findall(payload)
                value = numeric_value(numbers[-1]) if numbers else None
                method = method or 'last_number'
            if value is None:
                reason = 'no_number'
    return {'id': row['id'], 'valid': reason is None, 'invalid_reason': reason,
            'extraction': method, 'value': str(value) if value is not None else None,
            'correct': int(reason is None and value == numeric_value(row['reference']))}
