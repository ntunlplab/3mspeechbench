"""Run a model on a few rows through the Python API.

    pip install -e ".[voxtral]"
    vllm serve mistralai/Voxtral-Mini-3B-2507 --tokenizer_mode mistral \
        --config_format mistral --load_format mistral --host 127.0.0.1 --port 8001
    python examples/02_run_inference.py

The command-line equivalent, which also writes resumable records for the metrics, is
    python -m threem.infer.mcqa --dataset global_mmlu --lang en --model voxtral-mini --limit 20
"""
from itertools import islice

from threem import config, parsing, prompts
from threem.data import audio_of, load_split
from threem.models import get_model

DATASET, LANG = "global_mmlu", "en"

model = get_model("voxtral-mini", base_url="http://127.0.0.1:8001/v1")
model.max_new_tokens = config.MAX_NEW_TOKENS[DATASET]

for row in islice(load_split(DATASET, LANG), 5):
    reply = model.generate(audio_of(row), prompts.mcqa_prompt())
    prediction, method = parsing.parse_mcqa_response(
        reply, model.last_finish_reason, parsing.options_dict(row["choices"]))
    print(f"{row['id']:<28} {row['speaker_id']}  predicted={prediction} ({method})  gold={row['answer']}")
