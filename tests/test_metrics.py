import math
import unittest

from threem.metrics import mcqa
from threem.metrics import rouge as rouge_mod


class ConsistencyTest(unittest.TestCase):
    def test_pairwise_agreement_hand_computed(self):
        self.assertEqual(mcqa.pairwise_agreement([10, 0, 0, 0]), 1.0)
        self.assertAlmostEqual(mcqa.pairwise_agreement([7, 2, 1, 0]), 44 / 90)
        self.assertAlmostEqual(mcqa.pairwise_agreement([5, 5, 0, 0]), 40 / 90)
        self.assertAlmostEqual(mcqa.pairwise_agreement([3, 3, 2, 2]), 16 / 90)
        self.assertEqual(mcqa.pairwise_agreement([1, 1, 0, 0]), 0.0)
        self.assertTrue(math.isnan(mcqa.pairwise_agreement([1, 0, 0, 0])))
        self.assertTrue(math.isnan(mcqa.pairwise_agreement([0, 0, 0, 0])))

    def test_consistency_ignores_unparsed_and_undefined_items(self):
        rows = [("q1", "A")] * 7 + [("q1", "B")] * 2 + [("q1", "C")] + \
               [("q2", "D")] * 4 + [("q2", None)] * 6 + \
               [("q3", "A")] + [("q3", None)] * 9
        result = mcqa.consistency(rows)
        self.assertEqual(result["n_items"], 3)
        self.assertEqual(result["n_items_defined"], 2)
        self.assertAlmostEqual(result["consistency"], 100 * (44 / 90 + 1.0) / 2)

    def test_accuracy_uses_valid_denominator(self):
        rows = [("A", "A"), ("B", "A"), (None, "A"), ("C", "C")]
        result = mcqa.accuracy(rows)
        self.assertAlmostEqual(result["accuracy"], 100 * 2 / 3)
        self.assertAlmostEqual(result["accuracy_all"], 50.0)
        self.assertAlmostEqual(result["unparsed_rate"], 25.0)


class RougeTest(unittest.TestCase):
    def test_tokenizer(self):
        self.assertEqual(rouge_mod.tokenize("Hello, World! 42"), ["hello", "world", "42"])
        self.assertEqual(rouge_mod.tokenize("東京は晴れ"), list("東京は晴れ"))
        self.assertEqual(rouge_mod.tokenize("नमस्ते दुनिया"), ["नमस्ते", "दुनिया"])

    def test_scores_hand_computed(self):
        scores = rouge_mod.rouge("the cat sat on the mat", "the cat lay on the mat")
        self.assertAlmostEqual(scores["rouge1"], 5 / 6)
        self.assertAlmostEqual(scores["rouge2"], 3 / 5)
        self.assertAlmostEqual(scores["rougeL"], 5 / 6)
        self.assertEqual(rouge_mod.rouge("", "reference")["rouge1"], 0.0)
        self.assertEqual(rouge_mod.rouge("same text", "same text"), {"rouge1": 1.0, "rouge2": 1.0, "rougeL": 1.0})


if __name__ == "__main__":
    unittest.main()
