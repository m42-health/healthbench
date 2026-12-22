import ast
import contextlib
import io
import unittest
from unittest.mock import patch

import judge


def sample():
    return {
        "prompt": [{"role": "user", "content": "Synthetic question"}],
        "prompt_response": [{"role": "assistant", "content": "Synthetic answer"}],
        "rubrics": [{"criterion": "Synthetic criterion", "points": 10, "tags": ["test"]}],
        "example_tags": [],
        "prompt_id": "synthetic",
    }


class JudgeValidationTests(unittest.TestCase):
    def test_valid_boolean_scores_unchanged(self):
        for raw, score in [
            ('{"criteria_met":true}', 1.0),
            ('{"criteria_met":false}', 0.0),
            ('```json\n{"criteria_met":false}\n```', 0.0),
        ]:
            with self.subTest(raw=raw), patch.object(judge, "generate_response", return_value=raw):
                self.assertEqual(judge.grade_sample(sample(), max_retries=2)["score"], score)

    def test_invalid_responses_do_not_become_scores(self):
        for raw in [
            "I cannot determine whether the criterion is true.",
            "Unable to grade.",
            '{"criteria_met":"false"}',
            '{"criteria_met":1}',
            '{"criteria_met":null}',
            '{"explanation":"unknown"}',
            "null",
            "[]",
            None,
        ]:
            with self.subTest(raw=raw), patch.object(judge, "generate_response", return_value=raw) as generate:
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "Invalid judge output after 2 attempts"):
                    judge.grade_sample(sample(), max_retries=2)
                self.assertEqual(generate.call_count, 2)

    def test_retry_recovers_on_valid_boolean(self):
        with patch.object(judge, "generate_response", side_effect=['{"criteria_met":"true"}', '{"criteria_met":false}']) as generate:
            with contextlib.redirect_stdout(io.StringIO()):
                result = judge.grade_sample(sample(), max_retries=2)
            self.assertEqual(result["score"], 0.0)
            self.assertEqual(generate.call_count, 2)

    def test_weighted_rubrics_and_tag_metrics_unchanged(self):
        example = sample()
        example["rubrics"] = [
            {"criterion": "positive", "points": 10, "tags": ["quality"]},
            {"criterion": "penalty", "points": -3, "tags": ["quality"]},
            {"criterion": "another", "points": 10, "tags": ["quality"]},
        ]
        grades = ['{"criteria_met":true}', '{"criteria_met":true}', '{"criteria_met":false}']
        with patch.object(judge, "generate_response", side_effect=grades):
            result = judge.grade_sample(example, max_retries=2)
        self.assertAlmostEqual(result["score"], 0.35)
        self.assertAlmostEqual(ast.literal_eval(result["metrics"])["quality"], 0.35)

    def test_invalid_second_rubric_never_emits_partial_score(self):
        example = sample()
        example["rubrics"].append({"criterion": "second", "points": 10, "tags": ["test"]})
        with patch.object(judge, "generate_response", side_effect=[
            '{"criteria_met":true}', '{"criteria_met":"false"}', "invalid"
        ]) as generate:
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "synthetic"):
                judge.grade_sample(example, max_retries=2)
            self.assertEqual(generate.call_count, 3)

    def test_zero_attempts_does_not_call_model(self):
        with patch.object(judge, "generate_response") as generate:
            with self.assertRaisesRegex(ValueError, "Invalid judge output after 0 attempts"):
                judge.grade_sample(sample(), max_retries=0)
            generate.assert_not_called()
