"""Load one split of the benchmark and look at an item in all of its voices.

    pip install -e ".[data]"
    huggingface-cli login            # the dataset is gated
    python examples/01_load_data.py

Set THREEM_DATA_DIR to read a local copy (<subset>/<lang>/*.parquet) instead of the Hub.
"""
from collections import defaultdict
from itertools import islice

from threem.data import audio_of, load_split

rows = load_split("global_mmlu", "en")            # subsets: global_mmlu, cvqa, crosssum, samsum
by_item = defaultdict(list)
for row in islice(rows, 200):                     # streaming: only the first rows are fetched
    by_item[row["id"]].append(row)

item_id, voices = next(iter(by_item.items()))
first = voices[0]
print(f"item {item_id} ({first['subject']}): {first['question']}")
for letter, choice in zip("ABCD", first["choices"]):
    print(f"  {letter}. {choice}")
print(f"answer: {first['answer']}")

for row in voices:
    samples, sample_rate = audio_of(row).decode()
    print(f"  {row['speaker_id']}: {len(samples) / sample_rate:5.1f} s at {sample_rate} Hz, "
          f"asr_error={row['asr_error']:.3f}, asv_sim={row['asv_sim']:.3f}")
