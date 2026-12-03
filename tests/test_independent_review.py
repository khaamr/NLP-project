"""Reject incomplete reviews and report agreement without inventing human labels."""

import csv
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from sklearn.metrics import cohen_kappa_score

from scripts.review_public_clarifications import FIELDS, agreement, compare, prepare, read_ratings, visible_item


def items():
    return [{'review_id': str(i), 'question': 'Which record?', 'context': 'Two records are available.',
             'generated_question': 'Do you mean the old or the new version?',
             'case_id': str(i), 'method': 'probe', 'ambiguous': True} for i in range(10)]


def write_sheet(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


class IndependentReviewTests(unittest.TestCase):
    def test_nominal_agreement_matches_sklearn(self):
        a = dict(enumerate(['resolving', 'resolving', 'narrowing', 'unhelpful', 'unhelpful']))
        b = dict(enumerate(['resolving', 'narrowing', 'narrowing', 'unhelpful', 'resolving']))
        result = agreement(a, b)
        self.assertEqual(result['percent_agreement'], .6)
        self.assertAlmostEqual(result['cohens_kappa_nominal'], cohen_kappa_score(list(a.values()), list(b.values())))
        self.assertEqual(result['disagreement_ids'], [1, 4])

    def test_degenerate_kappa_is_undefined_and_mismatched_labels_are_rejected(self):
        result = agreement({'x': 'unhelpful'}, {'x': 'unhelpful'})
        self.assertEqual(result['percent_agreement'], 1.)
        self.assertIsNone(result['cohens_kappa_nominal'])
        for a, b in (({}, {}), ({'x': 'resolving'}, {'y': 'resolving'}), ({'x': 'unknown'}, {'x': 'resolving'})):
            with self.assertRaises(ValueError):
                agreement(a, b)

    def test_exports_are_blank_differently_ordered_and_hide_previous_ratings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'predictions.json').write_text('{}')
            source = root / 'clamber.jsonl'
            source.write_text('{}')
            output = root / 'sheets'
            with patch('scripts.review_public_clarifications.review_items', return_value=(items(), 'summary-hash')):
                self.assertEqual(prepare(output, root, source), 10)
                with self.assertRaises(FileExistsError):
                    prepare(output, root, source)
            sheets = []
            for name in ('a', 'b'):
                with (output / f'rater-{name}.csv').open(newline='') as stream:
                    reader = csv.DictReader(stream)
                    self.assertEqual(reader.fieldnames, list(FIELDS))
                    rows = list(reader)
                self.assertTrue(all(not row['rating'] and not row['reason'] for row in rows))
                self.assertFalse(any(key in rows[0] for key in ('method', 'ambiguous', 'previous_rating', 'reference')))
                with self.assertRaises(ValueError):
                    read_ratings(output / f'rater-{name}.csv', items())
                sheets.append([row['review_id'] for row in rows])
            self.assertNotEqual(sheets[0], sheets[1])
            self.assertEqual(set(sheets[0]), set(sheets[1]))

    def test_partial_duplicate_blank_reason_and_edited_question_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ratings.csv'
            rows = [{**visible_item(row), 'rating': 'resolving', 'reason': 'Identifies both versions.'} for row in items()]
            write_sheet(path, rows)
            self.assertEqual(len(read_ratings(path, items())), 10)
            for bad in (rows[:-1], [*rows, rows[0]], [{**rows[0], 'reason': ' '}, *rows[1:]],
                        [{**rows[0], 'original_question': 'changed'}, *rows[1:]]):
                write_sheet(path, bad)
                with self.assertRaises(ValueError):
                    read_ratings(path, items())

    def test_compare_checks_review_identity_sources_and_output_preservation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'predictions.json').write_text('{}')
            source = root / 'clamber.jsonl'
            source.write_text('{}')
            sheets = root / 'sheets'
            args = SimpleNamespace(run_dir=root, clamber=source, review_dir=sheets,
                                   rater_a=sheets / 'rater-a.csv', rater_b=sheets / 'rater-b.csv',
                                   reviewer_a='Synthetic fixture A', reviewer_b='Synthetic fixture B',
                                   output=root / 'agreement.json')
            with patch('scripts.review_public_clarifications.review_items', return_value=(items(), 'summary-hash')):
                prepare(sheets, root, source)
                for path in (args.rater_a, args.rater_b):
                    write_sheet(path, [{**visible_item(row), 'rating': 'resolving', 'reason': 'Synthetic test fixture.'}
                                      for row in items()])
                args.reviewer_b = args.reviewer_a
                with self.assertRaises(ValueError):
                    compare(args)
                args.reviewer_b = 'Synthetic fixture B'
                source.write_text('changed')
                with self.assertRaises(ValueError):
                    compare(args)
                source.write_text('{}')
                result = compare(args)
                self.assertEqual(result['agreement']['items'], 10)
                original = args.output.read_bytes()
                with self.assertRaises(FileExistsError):
                    compare(args)
                self.assertEqual(original, args.output.read_bytes())


if __name__ == '__main__':
    unittest.main()
