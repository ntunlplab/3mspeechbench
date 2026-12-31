# Datasheet: 3MSpeechBench and 3MSpeechBench-Lite

A short datasheet for the released data. The dataset card on the Hugging Face Hub
(<https://huggingface.co/datasets/ntunlplab/3MSpeechBench-Lite>; full release with 50 speakers
per language: <https://huggingface.co/datasets/ntunlplab/3MSpeechBench>) is the reference for
fields, per-language counts, speaker attributes and licences; this page summarizes
what matters for using the data with this repository.

## Motivation

Spoken-input benchmarks usually report one score per model. 3MSpeechBench fixes the
content and varies only the voice, so that a model can be scored both on whether it
is right and on whether it behaves the same for every speaker. It is an evaluation
set; it is not intended as training data.

## Composition

3MSpeechBench-Lite (the 10 evaluation speakers of each language):

| Subset | Task | Languages | Items | Realisations per item | Recordings | Hours |
|---|---|---:|---:|---|---:|---:|
| `global_mmlu` | multiple-choice QA | 12 | 23,627 (1,969 per language; 1,968 in `zht`) | 10 speakers | 236,270 | 2,353 |
| `cvqa` | visual multiple-choice QA | 9 | 7,841 | 10 speakers | 78,410 | 411 |
| `crosssum` | article summarization | 10 | 7,436 | 10 speakers | 74,360 | 4,574 |
| `samsum` | dialogue summarization | 1 (English) | 4,437 dialogues | 25 female–male voice pairs | 110,925 | 1,227 |
| **Total** | | 12 | 43,341 | | 499,965 | 8,565 |

The full release (`ntunlplab/3MSpeechBench`) has the same items read by all 50 speakers of
each language (600 speakers, 25 female and 25 male per language):

| Subset | Realisations per item | Recordings | Hours |
|---|---|---:|---:|
| `global_mmlu` | 50 speakers | 1,181,350 | 11,604 |
| `cvqa` | 50 speakers | 392,050 | 2,338 |
| `crosssum` | 50 speakers | 371,800 | 23,258 |
| `samsum` | 25 female–male voice pairs (as in Lite) | 110,925 | 1,227 |
| **Total** | | 2,056,125 | 38,427 |

The files of the ten evaluation speakers are identical in both releases; `speakers.csv` of
the full release marks them (`evaluation_speaker`).

Languages: English, Chinese (Simplified and Traditional), Korean, Japanese, Hindi,
Portuguese, Spanish, German, French, Italian, Russian (`en zhs zht ko ja hi pt es de fr it ru`).
All 12 languages are part of the paper's evaluation. Russian has all 1,969 Global MMLU
questions, 200 CVQA questions and 820 CrossSum articles. Each language has 10
evaluation speakers (5 female, 5 male), and the same 10 voices read every task of
that language. `speakers.csv`, a plain file next to the data (not a subset), holds one row of
coarse attributes per speaker.

One row is one item read by one speaker (`samsum`: one dialogue read by one voice
pair). Rows that share an `id` are the same item in different voices. The audio
contains the complete spoken input: for multiple choice, the question followed by the
four options, joined by the spoken English cue words "Question", "Option A" … "Option D".

### Sources

| Subset | Source | Items used |
|---|---|---|
| `global_mmlu` | [`CohereLabs/Global-MMLU`](https://huggingface.co/datasets/CohereLabs/Global-MMLU) | the culturally annotated questions (CS / CA labels), minus those that cannot be read aloud naturally |
| `cvqa` | [`afaji/cvqa`](https://huggingface.co/datasets/afaji/cvqa) | questions of the covered languages, with their images |
| `crosssum` | [`csebuetnlp/CrossSum`](https://huggingface.co/datasets/csebuetnlp/CrossSum) | BBC articles per language with same-language reference summaries |
| `samsum` | [SAMSum](https://aclanthology.org/D19-5409/) | chats with exactly one female and one male participant |

## Collection process

1. **Text preparation.** Rule-based filters remove items without a natural spoken form
   (formulas, code, tables, URLs, contact details).
2. **Speech synthesis.** Chatterbox Multilingual TTS (F5-TTS for Traditional Chinese),
   cloning each speaker's voice from a short reference recording. Question and options are synthesized separately and
   joined; long texts are split at punctuation and rejoined; each dialogue turn is read
   by the voice assigned to its participant.
3. **Quality gates.** Every recording is transcribed by two ASR systems (Qwen3-ASR and
   Omnilingual ASR; Traditional Chinese: Qwen3-ASR only) and scored with WER (CER for
   Chinese, Japanese, Korean); speaker
   similarity to the reference voice is measured with w2v-BERT 2.0 speaker embeddings.
   Recordings that fail a check are regenerated.

`construction/` contains a reference implementation of steps 2 and 3 (Chatterbox
synthesis only). Each row carries
its `asr_error` and `asv_sim`, so users can filter or stratify by quality.

## Speakers and consent-related restrictions

The voices are cloned from recordings of real people. The reference recordings, their
sources and any identifying information are **not distributed** — not in the dataset
and not in this repository. Only coarse attributes (gender, age group, nationality,
recording condition, speaking style) are released.

Access to the dataset is gated. By requesting access, users agree to use the data
for non-commercial research and evaluation only, not to train or adapt voice-cloning,
speech-synthesis or speaker-imitation systems with it, not to attempt to identify the
speakers or recover their reference recordings, and not to redistribute the audio.

## Recommended uses

* Benchmarking audio and multimodal LLMs on spoken input.
* Measuring how stable a model's behaviour is across speakers, genders and languages.

## Limitations

* All speech is synthetic and does not cover the full variation of human speech.
* Ten speakers per language (Lite) or fifty (full release) is a small sample of a language's
  speaker population. The ten evaluation speakers were chosen after a pilot for low ASR error,
  so they are not a random sample of the fifty.
* Content inherits the coverage and biases of the four source datasets.
* The paper's tables use a subset of the released items (see `docs/metrics.md`).

## Licences

The code in this repository is Apache-2.0. The data follows its sources: Global MMLU
Apache-2.0; CVQA per item (see `image_license`); CrossSum CC BY-NC-SA 4.0; SAMSum
CC BY-NC-ND 4.0. The benchmark as a whole is released for non-commercial research use;
the dataset card has the authoritative terms.
