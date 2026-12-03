"""Pin literal provider clock calls without changing recorded-day prompts."""

import json
import re


DATE = '03 Dec 2026'
FORMATS = {'%d %B %Y': '03 December 2026', '%d %b %Y': DATE}
CALL = re.compile(r'''\bstrftime_now\(\s*(?P<quote>["'])(?P<format>[^"']+)(?P=quote)\s*\)''')


def frozen_template(template):
    if not isinstance(template, str):
        raise ValueError('review a provider template mapping before freezing its clock')
    def replace(match):
        fmt = match.group('format')
        if fmt not in FORMATS:
            raise ValueError(f'unregistered provider clock format: {fmt}')
        return json.dumps(FORMATS[fmt])
    result = CALL.sub(replace, template)
    if re.search(r'\bstrftime_now\s*\(', result):
        raise ValueError('provider clock call does not use a supported literal format')
    return result


def render(tokenizer, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False, date_string=DATE,
                                         chat_template=frozen_template(tokenizer.chat_template))
    return text, tokenizer.encode(text, add_special_tokens=False)
