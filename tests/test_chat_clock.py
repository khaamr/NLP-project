"""Check deterministic template dates without altering provider delimiters."""

import unittest
import json

from abstention_chat_clock import frozen_template


class ChatClockTests(unittest.TestCase):
    def test_literal_date_is_independent_of_future_clock(self):
        template = '{{ strftime_now("%d %B %Y") }}'
        fixed = frozen_template(template)
        self.assertNotIn('strftime_now', fixed)
        self.assertEqual(json.loads(fixed[3:-3]), '03 December 2026')

    def test_native_boundaries_and_instructions_are_preserved(self):
        template = '<|im_start|>system\n{{ strftime_now("%d %b %Y") }}\nanswer only\n<|im_start|>user'
        frozen = frozen_template(template)
        expected = '<|im_start|>system\n{{ \"03 Dec 2026\" }}\nanswer only\n<|im_start|>user'
        self.assertEqual(expected, frozen)
        self.assertNotIn('<|im_end|>', frozen)

    def test_unreviewed_clock_calls_fail_explicitly(self):
        for template in ('{{ strftime_now(format_variable) }}', '{{ strftime_now("%H:%M") }}'):
            with self.assertRaises(ValueError):
                frozen_template(template)


if __name__ == '__main__':
    unittest.main()
