"""Checks of the packaged resources, the registry, the prompts and the data layer."""
import csv
import os
import subprocess
import sys
import unittest
from pathlib import Path

from threem import config, prompts
from threem.models import MODELS
from threem.subsets import in_paper, paper_ids

ROOT = Path(__file__).resolve().parent.parent


class ResourceTest(unittest.TestCase):
    def test_paper_subset_sizes(self):
        evaluated = lambda dataset: [lang for lang in config.DATASET_LANGUAGES[dataset] if in_paper(lang)]
        self.assertEqual(len(evaluated("global_mmlu")), 10)
        for lang in evaluated("global_mmlu"):
            self.assertEqual(len(paper_ids("global_mmlu", lang)), 1000)
        self.assertEqual(sum(len(paper_ids("crosssum", lang)) for lang in evaluated("crosssum")), 2173)
        self.assertFalse(in_paper("zht"))
        self.assertFalse(in_paper("ru"))
        self.assertEqual(len(paper_ids("samsum", "en")), 300)
        self.assertIsNone(paper_ids("cvqa", "en"))

    def test_registry_matches_leaderboard(self):
        with (ROOT / "docs" / "leaderboard.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual({spec.display_name for spec in MODELS.values()}, {row["model"] for row in rows})
        with_cvqa = {row["model"] for row in rows if row["dataset"] == "cvqa"}
        self.assertEqual({spec.display_name for spec in MODELS.values() if spec.supports_image}, with_cvqa)

    def test_readme_leaderboard_is_current(self):
        result = subprocess.run([sys.executable, str(ROOT / "scripts" / "render_leaderboard.py"), "--check"])
        self.assertEqual(result.returncode, 0)

    def test_prompts(self):
        self.assertIn('MUST be "Answer: $LETTER$"', prompts.mcqa_prompt())
        self.assertIn("1. Output Language: Chinese_Simplified\n", prompts.crosssum_prompt("zhs"))
        self.assertIn("1. Output Language: Chinese_Traditional\n", prompts.crosssum_prompt("zht"))
        self.assertIn("1. Output Language: Russian\n", prompts.crosssum_prompt("ru"))
        prompt = prompts.samsum_prompt("Amanda: I baked cookies.\nJerry: Sure!\nAmanda: See you")
        self.assertIn("The speakers in this conversation are: Amanda and Jerry.\n\nBased on", prompt)


@unittest.skipUnless(os.environ.get("THREEM_DATA_DIR"), "set THREEM_DATA_DIR to a local copy of the dataset")
class LocalDataTest(unittest.TestCase):
    def test_load_every_subset(self):
        from threem import data

        expected = {"global_mmlu": {"question", "choices", "answer", "subject"},
                    "cvqa": {"image", "question", "choices", "answer"},
                    "crosssum": {"article", "summary"},
                    "samsum": {"dialogue", "summary", "mix_id", "speaker_f", "speaker_m"}}
        for dataset, columns in expected.items():
            row = next(iter(data.load_split(dataset, "en")))
            self.assertTrue(columns <= set(row), dataset)
            clip = data.audio_of(row)
            samples, rate = clip.decode()
            self.assertAlmostEqual(len(samples) / rate, row["duration_s"], delta=0.05)
            chunks = clip.wav_chunks(5.0)
            self.assertEqual(len(chunks), -(-len(samples) // (5 * rate)))
            self.assertTrue(all(chunk[:4] == b"RIFF" for chunk in chunks))
        self.assertEqual(len(list(data.load_speakers())), 100)


if __name__ == "__main__":
    unittest.main()
