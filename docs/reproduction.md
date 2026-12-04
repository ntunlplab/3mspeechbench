# Reproducing the paper: what matches and what does not

This page separates three things for every model: what the paper's runs are **known**
to have done (from the inference code, the metadata stored with each result, and the
run logs), what this repository **implements**, and what is an **assumption** because
the corresponding launcher was not available when the repository was assembled.

The paper's runs were made with two code bases: the inference code this repository
is ported from, and a copy of it on the GPU cluster that added local serving for
Gemma 3n and Phi-4-MM, batched Gemma 4 inference and the Kimi-Audio runner. Only the
first was available here. For the second, the facts below come from the metadata it
wrote into every result (`backend`, served model name, number of audio parts,
precision, generation settings) and from the run logs.

## Settings shared by all models

| Setting | Paper | This repository |
|---|---|---|
| Prompts | Appendix of the paper | identical (`threem/prompts.py`) |
| Decoding | temperature 0 | temperature 0 / `do_sample=False` |
| Output limit | 8,192 tokens (multiple choice), 256 (summarization) | same |
| Audio windows for chunking models | 25 s (multiple choice; whole clip if shorter than 25 s), 29 s (CrossSum, only when the article lasts 30 s or more; SAMSum) | same (`threem/config.py`). The paper's text rounds this to "30-second chunking". |
| Trailing sliver | a last window shorter than 0.2 s is dropped | same |
| Items | see "Evaluation subset" in [`metrics.md`](metrics.md) | `--subset paper` |
| Audio container | 16-bit WAV | the release stores the same audio as 16-bit FLAC; adapters decode it to 16-bit WAV |

Checked: for 300 stored results per model (Gemma 3n E4B and Phi-4-MM, English,
Global MMLU and CrossSum), the number of audio parts recorded by the paper's run
equals the number of windows produced by the rule above in 299 cases for each model;
the exception is one question whose last window lasts 0.18 s.

## Per model

### Qwen3-Omni 30B (`qwen3-omni`)

* Known: vLLM in-process engine (vLLM 0.13), content order text, image, audio;
  whole recording as one audio input; temperature 0 with `top_p = 1`, `top_k = -1`,
  seed 1234; no talker / audio output.
* Implemented: ported from that code.
* Not carried over: the engine batch size of the paper's runs (up to 48 sequences);
  this adapter sends one request at a time, which should not change greedy outputs
  but was not verified.

### Voxtral Small 24B / Mini 3B (`voxtral-small`, `voxtral-mini`)

* Known: vLLM OpenAI-compatible server, request built with `mistral_common`
  (audio first, then text), whole recording as one audio input.
* Implemented: ported from that code. The default endpoint is
  `http://127.0.0.1:8001/v1`; the port is only a default (the paper's runs used
  several) and is set with `--base-url` or `THREEM_BASE_URL`.

### Gemma 4 E4B / E2B (`gemma-4-e4b`, `gemma-4-e2b`)

* Known: Hugging Face Transformers, `bfloat16`, thinking disabled, greedy decoding,
  windows as separate audio inputs. The paper's runs were **batched** (batch size
  16 on Global MMLU, 8 on CVQA and SAMSum, 1 to 2 on CrossSum).
* Implemented: the single-request path of the same code, `bfloat16` by default
  (`GEMMA4_DTYPE` overrides).
* Assumptions: (1) the batched runner was not available, so padding inside a batch
  may cause small numeric differences from this unbatched adapter; (2) **image
  input for CVQA** is our own addition, placed first in the message (image, audio
  windows, text). The code that produced the paper's Gemma 4 CVQA numbers was not
  available and the order it used is unknown. This path has not been run.

### Gemma 3n E4B / E2B (`gemma-3n-e4b`, `gemma-3n-e2b`)

* Known: served by a local vLLM 0.13 server through its OpenAI-compatible API,
  under the model names `google/gemma-3n-E4B-it` / `google/gemma-3n-E2B-it`; each
  window is one audio input; the multimodal limit was raised to 16 audio inputs per
  prompt; on CVQA one request was in flight at a time. On SAMSum the server
  launcher set `VLLM_PAD_AUDIO_CHUNKS=1 VLLM_PAD_AUDIO_SECONDS=29`, introduced
  because vLLM 0.13 crashes on prompts whose audio inputs have unequal lengths.
* Known deviation inside the paper's data: on English CrossSum, the Gemma 3n
  results for 105 long articles (1,050 of 3,000 summaries) were produced from the
  whole recording instead of 29 s windows and were not re-run.
* Implemented: a generic OpenAI-compatible adapter (image, audio windows, text;
  base64 WAV). Its request format is the one of the earlier hosted-API runs of the
  same models, not a port of the cluster's client.
* Assumptions: the vLLM launch command is not reproduced here, and the code behind
  the two `VLLM_PAD_*` variables was not available. `THREEM_PAD_AUDIO_SECONDS=29`
  pads every window with trailing silence to 29 s, which is our reading of those
  variables; it is **off by default**, and whether padding was also active for
  datasets other than SAMSum is unknown.

  Example:

  ```bash
  export THREEM_BASE_URL=http://127.0.0.1:8000/v1
  export THREEM_SERVED_MODEL=google/gemma-3n-E4B-it
  python -m threem.infer.mcqa --dataset global_mmlu --model gemma-3n-e4b --subset paper
  ```

### Phi-4-MM (`phi-4-mm`)

* Known: served by a local vLLM 0.13 server with the model's LoRA adapters; audio
  requests went to the adapter served as `speech`, image + audio requests (CVQA) to
  the one served as `vision`. CVQA images were downscaled to a long side of 1,344
  pixels because full-size photos crashed the server's image transform. The
  earlier hosted-API client retried a request once without its last audio window
  when the processor rejected it.
* Implemented: the generic adapter with `image_max_side=1344` and that retry.
  Set the adapter names of your server:

  ```bash
  export THREEM_BASE_URL=http://127.0.0.1:8000/v1
  export THREEM_SERVED_MODEL=speech THREEM_SERVED_MODEL_IMAGE=vision
  ```

* Assumptions: the resampling filter (Lanczos) and the JPEG re-encoding of
  downscaled images are ours; the vLLM launch command is not reproduced. In a
  sample of 600 stored CrossSum results the retry was never used, and whether the
  cluster's client kept it is unknown.

### Kimi-Audio 7B (`kimi-audio`)

* Known: run with the official `kimia_infer` package on one GPU, temperature 0,
  text output only. It was not evaluated on CVQA (no image input).
* Implemented: an adapter written against the public `kimia_infer` API.
* Assumptions: **everything except the facts above.** The runner used for the
  paper was not available, so the message layout (text instruction, then the
  whole recording as one audio input, no windows) and all sampling arguments other than `text_temperature = 0` (they are the
  values of the official example) are ours. The API does not report a finish
  reason, so truncated replies cannot be detected for this model.

## Metrics

* Accuracy, C<sup>qa</sup>, ROUGE and the scoring step of C<sup>sum</sup> reproduce
  the paper's values exactly when given the paper's model outputs (details in
  [`metrics.md`](metrics.md)).
* C<sup>sum</sup> extraction follows the paper's schedule by default: the
  temperature-0 run, two temperature-0 re-runs over the summaries still without a
  valid extraction, then one pass at temperature 0.1
  (`--csum-extract-temperatures 0,0,0,0.1`). In the paper's run 256 extractions
  were recovered at 0.1 and about 0.5% of the item groups stayed unscored.
  Extraction and alignment were not re-run for this release; LLM outputs depend on
  the served build of the extractor.
* Empty replies: none of the paper's summarization outputs was empty. If a model
  returns one, BERTScore counts it as 0 and ROUGE leaves the row out, as the
  paper's scripts would have; for multiple choice it is an unparsed answer.
* The answer parser is the newer one for Global MMLU and the earlier one for CVQA
  (`--parser auto`), as in the paper.

## Not verified in this repository

No model adapter was executed against a real model, BERTScore was not re-run, and
C<sup>sum</sup> was not re-run with a real extractor. Expect differences of the
size of run-to-run serving noise, plus the assumptions listed above.
