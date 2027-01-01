# 3MSpeechBench: Measuring Behavioral Consistency of Multimodal LLMs across Speakers and Languages

**Sheng-Lun Wei\*<sup>1</sup>, Yu-Ling Liao\*<sup>1</sup>, Hen-Hsen Huang<sup>2</sup>, Hsin-Hsi Chen<sup>1,3</sup>**
<br><sup>1</sup>Department of Computer Science and Information Engineering, National Taiwan University ·
<sup>2</sup>Institute of Information Science, Academia Sinica ·
<sup>3</sup>AI Research Center (AINTU), National Taiwan University
<br>\*Equal contribution. ICLR 2027.

[![Paper](https://img.shields.io/badge/Paper-ICLR%202027-b31b1b)](#citation)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-yellow)](https://huggingface.co/datasets/ntunlplab/3MSpeechBench-Lite)
[![Demo](https://img.shields.io/badge/Demo-listen-blue)](https://ntunlplab.github.io/3mspeechbench-demo/)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-results-green)](#leaderboard)

![Overview of the 3MSpeechBench construction pipeline and evaluation](assets/overview.png)

## TL;DR

3MSpeechBench is a multilingual, multi-speaker, multi-task spoken benchmark for audio
and multimodal LLMs. Four text benchmarks are rendered as speech in 12 languages, and
every item is read by several cloned voices. The content is fixed and only the voice
changes, so a model is scored on two things: whether its output is right
(**performance**) and whether it gives the same output to every speaker
(**consistency**). This repository contains the evaluation code, the metrics, the
model adapters used in the paper, and a reference implementation of the construction
pipeline.

> **Project page: [ntunlplab.github.io/3mspeechbench-demo](https://ntunlplab.github.io/3mspeechbench-demo/)**
> Listen to the same item in ten voices, try the consistency metrics, and browse the leaderboard.

## Benchmark at a glance

This release (3MSpeechBench-Lite) has the 10 evaluation speakers per language used in
the paper (5 female, 5 male). Hours are measured on the released audio. Chinese has two
splits, Simplified (`zhs`) and Traditional (`zht`). All 12 languages are part of the
paper's evaluation, and the leaderboard below is the paper's overview table.

| Task | Source | Languages | Items | Speech |
|---|---|---:|---:|---:|
| Spoken Global MMLU (multiple-choice QA) | Global MMLU | 12 | 23,627 | 2,353 h |
| Spoken CVQA (visual multiple-choice QA) | CVQA | 9 | 7,841 | 411 h |
| Spoken CrossSum (article summarization) | CrossSum | 10 | 7,436 | 4,574 h |
| Spoken SAMSum (dialogue summarization) | SAMSum | English | 4,437 dialogues × 25 voice pairs | not released |
| **Total released** | | 12 | 389,040 recordings | **7,338 h** |

Spoken SAMSum is part of the paper's evaluation, but its recordings are not released: the
SAMSum licence (CC BY-NC-ND 4.0) does not allow sharing adaptations, and whether synthesized
speech counts as one is unsettled, so the audio is withheld until the SAMSum authors agree.
The synthesis code is in [`construction/`](construction/) (`tts_dialogue.py`) and the
4,437 dialogue IDs, with the 300 used in the paper's tables, are in
[`construction/samsum_dialogue_ids.csv`](construction/samsum_dialogue_ids.csv); the dialogues
themselves are not redistributed.

Spoken Global MMLU is built from
[`CohereLabs/Global-MMLU`](https://huggingface.co/datasets/CohereLabs/Global-MMLU),
filtered to its culturally annotated subset (1,969 questions per language; 1,968 in `zht`).
See [`docs/datasheet.md`](docs/datasheet.md) for composition, collection and limitations.

### Full release (50 speakers per language)

The full release, [`ntunlplab/3MSpeechBench`](https://huggingface.co/datasets/ntunlplab/3MSpeechBench),
has all 50 speakers of every language (600 speakers, 25 female and 25 male per language):
the same 38,904 items in 1,945,200 recordings and 37,126 hours of speech (SAMSum is not
released in either). Its files for the ten evaluation speakers are identical to
3MSpeechBench-Lite, and its `speakers.csv` marks them (`evaluation_speaker`). The code reads
either repository:

```bash
export THREEM_HF_REPO=ntunlplab/3MSpeechBench
```

## Installation

```bash
git clone https://github.com/ntunlplab/3mspeechbench.git
cd 3mspeechbench

# Core: answer parsing, accuracy, C^qa, ROUGE and the C^sum client (scores existing records)
pip install -e .

# With data loading from the Hugging Face Hub (needed for inference)
pip install -e ".[data]"

# With BERTScore for the summarization tasks
pip install -e ".[data,summarization]"

# With a model back-end: voxtral | qwen | gemma4
pip install -e ".[voxtral]"

# Everything except the local GPU back-ends
pip install -e ".[all]"
```

Python 3.10 or newer. Gemma 3n and Phi-4-MM are called through an OpenAI-compatible
endpoint and need only the `data` extra; Kimi-Audio is installed from its own
repository. `import threem` and the metrics need no GPU library; each model adapter
imports its back-end only when it is used.

## Repository layout

```
src/threem/       Python package
  data.py           loading from the Hugging Face dataset
  prompts.py        task prompts
  parsing.py        answer parsing for multiple choice
  models/           model adapters (one base class, nine models)
  infer/            python -m threem.infer.mcqa · python -m threem.infer.summarization
  metrics/          python -m threem.metrics (accuracy, C^qa, BERTScore, ROUGE, C^sum)
  resources/        item lists of the paper's evaluation subset
examples/         01_load_data.py · 02_run_inference.py · 03_evaluate.py
scripts/          run_mcqa.sh · run_summarization.sh · reproduce_tables.sh · render_leaderboard.py
construction/     benchmark construction: TTS synthesis and ASR / ASV quality gates
docs/             add_a_model.md · datasheet.md · metrics.md · reproduction.md · leaderboard.csv
tests/            unit tests (pytest)
assets/           overview.png
```

## Data

The data is a gated dataset on the Hugging Face Hub:
[`ntunlplab/3MSpeechBench-Lite`](https://huggingface.co/datasets/ntunlplab/3MSpeechBench-Lite).
The full release with all 50 speakers per language is
[`ntunlplab/3MSpeechBench`](https://huggingface.co/datasets/ntunlplab/3MSpeechBench) (same
schema); set `THREEM_HF_REPO=ntunlplab/3MSpeechBench` to read it instead.
Request access on the dataset page (requests are reviewed manually; the terms restrict use
to non-commercial research and prohibit training voice-cloning systems), then log in:

```bash
huggingface-cli login
```

The code streams rows from the Hub; nothing has to be downloaded by hand.

```python
from threem.data import load_split, audio_of

rows = load_split("global_mmlu", "en")          # configs: global_mmlu, cvqa, crosssum
row = next(iter(rows))
row["id"], row["speaker_id"], row["question"], row["choices"], row["answer"]
samples, sample_rate = audio_of(row).decode()   # the full spoken prompt
```

Splits are language codes (`en zhs zht ko ja hi pt es de fr it ru`; `zhs` is Simplified and
`zht` Traditional Chinese). One row is one item read
by one speaker; rows that share an `id` are the same item in different voices. The audio already contains the
whole spoken input — for multiple choice, the question and the four options.

Environment variables: `THREEM_HF_REPO` selects another dataset repository;
`THREEM_DATA_DIR` reads a local copy with the published layout
(`<subset>/<lang>/*.parquet`) instead of the Hub; this is also how `samsum` is read after
synthesizing it yourself.

## Evaluate a model

```bash
# 1. inference: one JSON line per row, resumable
python -m threem.infer.mcqa --dataset global_mmlu --lang en --model voxtral-mini
python -m threem.infer.summarization --dataset crosssum --lang en --model voxtral-mini

# 2. metrics
python -m threem.metrics --dataset global_mmlu --model voxtral-mini
python -m threem.metrics --dataset crosssum --model voxtral-mini --metrics bertscore,rouge,csum
```

Records are written to `outputs/<dataset>/<model>/<lang>.jsonl`; rows already present
are skipped, so an interrupted run is simply started again. `--lang all` runs every
language of a dataset, `--limit N` makes a smoke test, and `--subset paper` restricts a
run to the items evaluated in the paper.

Server-backed models need their server first, for example:

```bash
vllm serve mistralai/Voxtral-Mini-3B-2507 \
    --tokenizer_mode mistral --config_format mistral --load_format mistral \
    --host 127.0.0.1 --port 8001
python -m threem.infer.mcqa --dataset global_mmlu --lang en --model voxtral-mini \
    --base-url http://127.0.0.1:8001/v1
```

Available models: `qwen3-omni`, `voxtral-small`, `voxtral-mini`, `gemma-4-e4b`,
`gemma-4-e2b`, `gemma-3n-e4b`, `gemma-3n-e2b`, `kimi-audio`, `phi-4-mm`
(back-ends and settings in [`docs/add_a_model.md`](docs/add_a_model.md)).
`scripts/run_mcqa.sh` and `scripts/run_summarization.sh` run all languages of a dataset
and score them; [`examples/`](examples/) shows the same steps through the Python API.

Metrics in one line each (definitions in [`docs/metrics.md`](docs/metrics.md)):

* **Accuracy** — correct answers over validly parsed answers.
* **C<sup>qa</sup>** — probability that two speakers of the same question get the same answer.
* **BERTScore** — F1 with `xlm-roberta-large` against the reference summary; ROUGE-1/2/L is also computed.
* **C<sup>sum</sup>** — mean pairwise Jaccard of the content units (entities, times and numbers,
  propositions) that an LLM extracts from the summaries of one item and aligns across
  them. It needs an OpenAI-compatible extractor endpoint (`THREEM_EXTRACTOR_BASE_URL`).

## Leaderboard

Performance and speaker consistency (%), macro-averaged over the languages of each
task. Models without image input are not evaluated on Spoken CVQA (–). Per-language
scores and ROUGE are in [`docs/leaderboard.csv`](docs/leaderboard.csv). The table is
generated by `python scripts/render_leaderboard.py`; do not edit it by hand.

<!-- LEADERBOARD:BEGIN -->
<table>
<tr><th rowspan="2">Model</th><th colspan="2">Spoken Global MMLU</th><th colspan="2">Spoken CVQA</th><th colspan="2">Spoken CrossSum</th><th colspan="2">Spoken SAMSum</th></tr>
<tr><th>Acc</th><th>C<sup>qa</sup></th><th>Acc</th><th>C<sup>qa</sup></th><th>BERTScore</th><th>C<sup>sum</sup></th><th>BERTScore</th><th>C<sup>sum</sup></th></tr>
<tr><td>Qwen3-Omni 30B</td><td align="right">77.5</td><td align="right">83.1</td><td align="right">77.4</td><td align="right">83.0</td><td align="right">88.4</td><td align="right">40.6</td><td align="right">91.1</td><td align="right">55.5</td></tr>
<tr><td>Voxtral Small 24B</td><td align="right">65.0</td><td align="right">68.9</td><td align="right">–</td><td align="right">–</td><td align="right">89.4</td><td align="right">48.3</td><td align="right">91.8</td><td align="right">61.6</td></tr>
<tr><td>Voxtral Mini 3B</td><td align="right">47.0</td><td align="right">53.4</td><td align="right">–</td><td align="right">–</td><td align="right">88.7</td><td align="right">40.6</td><td align="right">91.4</td><td align="right">51.6</td></tr>
<tr><td>Gemma 4 E4B</td><td align="right">64.6</td><td align="right">69.2</td><td align="right">60.6</td><td align="right">70.9</td><td align="right">88.6</td><td align="right">38.7</td><td align="right">91.4</td><td align="right">53.3</td></tr>
<tr><td>Gemma 4 E2B</td><td align="right">52.6</td><td align="right">58.8</td><td align="right">51.4</td><td align="right">63.0</td><td align="right">88.2</td><td align="right">32.2</td><td align="right">91.0</td><td align="right">46.3</td></tr>
<tr><td>Gemma 3n E4B</td><td align="right">50.8</td><td align="right">54.9</td><td align="right">59.4</td><td align="right">68.1</td><td align="right">88.1</td><td align="right">33.9</td><td align="right">91.2</td><td align="right">47.5</td></tr>
<tr><td>Gemma 3n E2B</td><td align="right">43.2</td><td align="right">48.1</td><td align="right">52.3</td><td align="right">61.2</td><td align="right">87.9</td><td align="right">30.6</td><td align="right">91.1</td><td align="right">44.3</td></tr>
<tr><td>Kimi-Audio 7B</td><td align="right">52.8</td><td align="right">63.9</td><td align="right">–</td><td align="right">–</td><td align="right">88.3</td><td align="right">39.6</td><td align="right">91.6</td><td align="right">56.7</td></tr>
<tr><td>Phi-4-MM</td><td align="right">33.3</td><td align="right">46.9</td><td align="right">41.6</td><td align="right">64.1</td><td align="right">87.5</td><td align="right">31.6</td><td align="right">90.8</td><td align="right">46.6</td></tr>
</table>
<!-- LEADERBOARD:END -->

These numbers are computed on the paper's evaluation subset (`--subset paper`): 1,000
questions per language for Spoken Global MMLU, all of Spoken CVQA, up to 300 articles
per language for Spoken CrossSum and 300 dialogues for Spoken SAMSum.

## Reproducing the paper

```bash
scripts/reproduce_tables.sh                       # all nine models, four tasks, paper subset
scripts/reproduce_tables.sh voxtral-mini          # or selected models
SKIP_INFERENCE=1 scripts/reproduce_tables.sh      # only re-score existing records
```

The script writes `outputs/leaderboard_reproduced.csv` in the format of
`docs/leaderboard.csv`. Prompts, decoding settings (greedy, at most 8,192 new tokens
for question answering and 256 for summarization), audio chunking and answer parsing
follow the paper's runs. Model outputs still depend on the serving stack and library
versions, and C<sup>sum</sup> depends on the extractor model, so expect small differences;
[`docs/reproduction.md`](docs/reproduction.md) states, model by model, what is known
about the paper's serving setup, what this repository implements and what is an
assumption; [`docs/metrics.md`](docs/metrics.md) lists what was verified for the metrics.

## Building your own spoken benchmark

[`construction/`](construction/) is a reference implementation of the pipeline that
produced the audio: voice-cloned synthesis with Chatterbox for multiple-choice items,
long articles and two-voice dialogues (the Traditional Chinese split was synthesised with
F5-TTS, which is not included); an ASR gate with two recognizers; a
speaker-similarity gate; and regeneration of the recordings that fail. See
[`construction/README.md`](construction/README.md). Speaker reference recordings are
not distributed; bring your own, recorded or licensed with consent for voice cloning.

## Adding a model

Implement one method, `generate(audio, prompt, image=None) -> str`, register the class,
and run the same commands. [`docs/add_a_model.md`](docs/add_a_model.md) has a template
and explains how to submit results to the leaderboard.

## Citation

```bibtex
@inproceedings{wei2027threemspeechbench,
  title     = {3MSpeechBench: Measuring Behavioral Consistency of Multimodal LLMs across Speakers and Languages},
  author    = {Wei, Sheng-Lun and Liao, Yu-Ling and Huang, Hen-Hsen and Chen, Hsin-Hsi},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License and acknowledgements

The code is released under the [Apache License 2.0](LICENSE). Source texts and images keep
the licences of their sources (Global MMLU: Apache-2.0; CrossSum: CC BY-NC-SA 4.0; CVQA:
per item). The synthesized audio is released for non-commercial research use, the CrossSum
audio under CC BY-NC-SA 4.0; the SAMSum audio (source licence CC BY-NC-ND 4.0) is not
released until the SAMSum authors agree. The access terms on the
[dataset card](https://huggingface.co/datasets/ntunlplab/3MSpeechBench-Lite) protect the
privacy and personality rights of the speakers, which the source licences do not cover. We
ask users to refer others to the gated repository instead of re-hosting the audio, so that
removal requests can be honored: a speaker who wants their voice removed can write to
weisl@nlg.csie.ntu.edu.tw or ylliao@nlg.csie.ntu.edu.tw, and their recordings will be
deleted from the release.

3MSpeechBench builds on
[Global MMLU](https://huggingface.co/datasets/CohereLabs/Global-MMLU),
[CVQA](https://huggingface.co/datasets/afaji/cvqa),
[CrossSum](https://huggingface.co/datasets/csebuetnlp/CrossSum) and
[SAMSum](https://aclanthology.org/D19-5409/), and on
[Chatterbox Multilingual TTS](https://huggingface.co/ResembleAI/chatterbox),
[F5-TTS](https://github.com/SWivid/F5-TTS),
[Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B),
[Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) and
[w2v-BERT 2.0](https://huggingface.co/facebook/w2v-bert-2.0). We thank their authors.
