import json
import math
import tempfile
import unittest
from pathlib import Path

from threem.metrics import csum


class UnitTest(unittest.TestCase):
    def test_span_copy_and_units(self):
        summary = "Apple bought Beats in 2014."
        parsed = csum.validate_span_copy({
            "entities": [{"text": "Apple", "type": "ORG"}, {"text": "Google", "type": "ORG"}],
            "time_numbers": [{"text": "2014", "kind": "TIME"}],
            "propositions": [{"predicate": "bought", "arg0": "Apple", "arg1": "Beats", "negated": False},
                             {"predicate": "sold", "arg0": "Apple", "arg1": "Beats"}],
        }, summary)
        units = csum.build_units(parsed)
        self.assertEqual(units["E"], {"ENT::ORG::Apple"})
        self.assertEqual(units["T"], {"TIME::2014"})
        self.assertEqual(units["P"], {"PROP::bought::Apple::Beats::POS"})
        self.assertEqual(csum.build_units(csum.units_to_parsed(units)), units)

    def test_jaccard(self):
        self.assertTrue(math.isnan(csum.jaccard(set(), set())))
        self.assertEqual(csum.jaccard({"a"}, set()), 0.0)
        self.assertAlmostEqual(csum.pairwise_jaccard([{"a", "b"}, {"a"}, {"a", "b", "c"}]),
                               (1 / 2 + 2 / 3 + 1 / 3) / 3)
        self.assertAlmostEqual(csum.pairwise_jaccard([set(), set(), {"a"}]), 0.0)   # the empty-empty pair is skipped

    def test_resolve_mapping(self):
        units = ["ENT::ORG::Apple", "ENT::ORG::AppleInc.", "ENT::PER::Cook"]
        self.assertEqual(csum.resolve_mapping({"1": "2", "3": "3"}, units),
                         {"ENT::ORG::Apple": "ENT::ORG::AppleInc.", "ENT::PER::Cook": "ENT::PER::Cook"})
        self.assertEqual(csum.resolve_mapping({"1. ENT::ORG::Apple": "2. ENT::ORG::AppleInc."}, units),
                         {"ENT::ORG::Apple": "ENT::ORG::AppleInc."})
        # an undecodable canonical value keeps the unit instead of dropping it
        self.assertEqual(csum.resolve_mapping({"ENT::PER::Cook": "Tim Cook"}, units),
                         {"ENT::PER::Cook": "ENT::PER::Cook"})


class PipelineTest(unittest.TestCase):
    def test_compute_with_fake_llm(self):
        summaries = ["Apple bought Beats.", "Apple Inc. bought Beats.", "Nothing happened."]
        calls = {"extract": 0, "align": 0}

        def chat(messages, temperature, max_tokens):
            user = messages[-1]["content"]
            if "INPUT_JSON" in user:
                calls["extract"] += 1
                payload = json.loads(user.split("INPUT_JSON:\n", 1)[1].split("\n\nReturn ONLY", 1)[0])
                items = []
                for item in payload["items"]:
                    name = "Apple Inc." if "Apple Inc." in item["summary"] else "Apple"
                    entities = [{"text": name, "type": "ORG"}] if "Apple" in item["summary"] else []
                    items.append({"id": item["id"], "entities": entities, "time_numbers": [], "propositions": []})
                return "```json\n" + json.dumps({"items": items}) + "\n```"
            calls["align"] += 1
            return json.dumps({"1": "2", "2": "2"})      # answer with list numbers, as real models do

        records = [{"id": "x", "realisation": f"s{i}", "summary": s} for i, s in enumerate(summaries)]
        with tempfile.TemporaryDirectory() as tmp:
            result = csum.compute(records, "crosssum", "en", Path(tmp), chat=chat, group_size=3, backoff=0)
            # pairs: (Apple Inc., Apple Inc.) = 1, two pairs with an empty set = 0
            self.assertAlmostEqual(result["csum"], 100 / 3)
            self.assertEqual((result["n_items"], result["n_items_skipped"]), (1, 0))
            self.assertEqual(calls, {"extract": 1, "align": 1})
            again = csum.compute(records, "crosssum", "en", Path(tmp), chat=chat, group_size=3, backoff=0)
            self.assertAlmostEqual(again["csum"], 100 / 3)
            self.assertEqual(calls, {"extract": 1, "align": 1})          # served from the cache
            incomplete = csum.compute(records[:2], "crosssum", "en", Path(tmp), chat=chat, group_size=3, backoff=0)
            self.assertEqual((incomplete["n_items"], incomplete["n_items_skipped"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
