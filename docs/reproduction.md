# Reproducing the paper: what matches and what does not

For every model this page states what the paper's runs did, what this repository
implements, and what still differs. The adapters are ported from the inference code
of the paper's runs, including the launchers used on the GPU cluster; the launch
recipes below keep only the model-related flags.

## Settings shared by all models

| Setting | Paper | This repository |
|---|---|---|
| Prompts | Appendix of the paper | identical (`threem/prompts.py`) |
| Decoding | temperature 0 | temperature 0 / `do_sample=False` |
| Chunking models | Gemma 3n, Gemma 4, Phi-4-MM get windows; Qwen3-Omni, Voxtral and Kimi-Audio get the whole recording | same |
| Output limit | 8,192 tokens (multiple choice), 256 (summarization) | same |
| Audio windows for chunking models | 25 s (multiple choice; whole clip if shorter than 25 s), 29 s (CrossSum, only when the article lasts 30 s or more; SAMSum) | same (`threem/config.py`). The paper's text rounds this to "30-second chunking". |
| Trailing sliver | a last window shorter than 0.2 s is dropped (introduced during the first Global MMLU runs) | same |
| Items | see "Evaluation subset" in [`metrics.md`](metrics.md) | `--subset paper` |
| Audio container | 16-bit WAV | the release stores the same audio as 16-bit FLAC; adapters decode it to 16-bit WAV |

Checked: for 300 stored results per model (Gemma 3n E4B and Phi-4-MM, English,
Global MMLU and CrossSum), the number of audio parts recorded by the paper's run
equals the number of windows produced by the rule above in 299 cases for each model;
the exception is one question whose last window lasts 0.18 s.

## Per model

All servers ran vLLM 0.13 with `--dtype bfloat16`. `--gpu-memory-utilization`,
`--max-num-seqs` and ports were chosen per job to share cards and are not part of
the recipe.

### Qwen3-Omni 30B (`qwen3-omni`)

* Paper: vLLM in-process engine, content order text, image, audio; whole recording
  as one audio input; temperature 0 with `top_p = 1`, `top_k = -1`, seed 1234;
  text output only.
* Here: ported from that code.
* Differs: the paper's runs submitted up to 48 requests per engine step; this
  adapter sends one at a time.

### Voxtral Small 24B / Mini 3B (`voxtral-small`, `voxtral-mini`)

* Paper: vLLM server, request built with `mistral_common` (audio first, then
  text), whole recording as one audio input, temperature 0.

  ```bash
  vllm serve mistralai/Voxtral-Mini-3B-2507 --dtype bfloat16 \
      --tokenizer_mode mistral --config_format mistral --load_format mistral \
      --max-model-len 32768 --limit-mm-per-prompt '{"audio":1}' --port 8001
  ```

* Here: ported from that code. The default endpoint is `http://127.0.0.1:8001/v1`;
  the port is only a default (set `--base-url` or `THREEM_BASE_URL`).

### Gemma 4 E4B / E2B (`gemma-4-e4b`, `gemma-4-e2b`)

* Paper: Hugging Face Transformers (`AutoModelForMultimodalLM`), `bfloat16`,
  `device_map="auto"`, thinking disabled, `do_sample=False`. One message: image
  (CVQA) first, then one audio item per window, then the text instruction.
  Requests were batched with left padding (batch size 16 on Global MMLU, 8 on CVQA
  and SAMSum, 1 to 2 on CrossSum), falling back to single requests when the
  processor could not batch or memory ran out.
* Here: the single-request path of the same code, same message layout, `bfloat16`.
* Differs: no batching. Padding inside a batch can change floating-point results
  slightly, so outputs may differ from the paper's batched runs in rare cases.

### Gemma 3n E4B / E2B (`gemma-3n-e4b`, `gemma-3n-e2b`)

* Paper: local vLLM server, OpenAI-compatible API. One message: image (CVQA), one
  `input_audio` part per window, text; temperature 0, `top_p = 1`.

  ```bash
  vllm serve google/gemma-3n-E4B-it --dtype bfloat16 --max-model-len 16384 \
      --limit-mm-per-prompt '{"audio":16,"image":1}'
  # CrossSum: --max-model-len 32768 --limit-mm-per-prompt '{"audio":48}'
  # SAMSum:   --max-model-len 8192  --limit-mm-per-prompt '{"audio":16}'
  ```

* **Audio padding.** vLLM 0.13 stacks the audio features of everything in one
  scheduler step and the engine dies when clips differ in length. For CrossSum and
  SAMSum the client therefore padded every audio window of a request with trailing
  silence to one common length of at least 29 s (the window length), so every clip
  the engine saw had the same size. Set `THREEM_PAD_AUDIO_SECONDS=29` to do the
  same. The Global MMLU and CVQA launchers did not set it; there a crashed
  engine was restarted and the request repeated (next point), and CVQA was run
  with one request in flight.
* **Retry.** When a request failed, the client waited for the server to answer on
  `/health` and retried once; if the request carried several windows, the retry
  sent the whole recording as a single audio input. Ported.
* Known deviation inside the paper's data: on English CrossSum, the Gemma 3n
  results for 105 long articles (1,050 of 3,000 summaries) were produced from the
  whole recording instead of 29 s windows and were not re-run.
* Here: port of that client (HTTP through `requests` instead of the `openai`
  package).

  ```bash
  export THREEM_BASE_URL=http://127.0.0.1:8000/v1
  export THREEM_SERVED_MODEL=google/gemma-3n-E4B-it
  export THREEM_PAD_AUDIO_SECONDS=29        # CrossSum and SAMSum
  python -m threem.infer.summarization --dataset crosssum --model gemma-3n-e4b --subset paper
  ```

### Phi-4-MM (`phi-4-mm`)

* Paper: same server and client as Gemma 3n, with the model's LoRA adapters.
  Audio requests went to the adapter served as `speech`, image + audio requests
  (CVQA) to the one served as `vision`.

  ```bash
  vllm serve microsoft/Phi-4-multimodal-instruct --dtype bfloat16 --trust-remote-code \
      --max-model-len 16384 --limit-mm-per-prompt '{"audio":16,"image":1}' \
      --enable-lora --max-lora-rank 320 --max-loras 2 \
      --lora-modules speech=<weights>/speech-lora vision=<weights>/vision-lora
  export THREEM_BASE_URL=http://127.0.0.1:8000/v1
  export THREEM_SERVED_MODEL=speech THREEM_SERVED_MODEL_IMAGE=vision
  ```

* **Images.** CVQA images whose longer side exceeds 1,344 pixels were downscaled
  to that size and re-encoded as JPEG (quality 92), because larger photos crash
  vLLM's image transform for this model; smaller images were sent unchanged. No
  other model's images were resized. Ported (`image_max_side=1344`).
* No audio padding was used for this model; the retry rule is the one above.

### Kimi-Audio 7B (`kimi-audio`)

* Paper: the official `kimia_infer` package, `load_detokenizer=False`, one request
  at a time. Messages: the text instruction, then the whole recording as one
  audio message (no windows). Sampling arguments: `text_temperature = 0`,
  `audio_temperature = 0`, `audio_top_k = 5`, both repetition penalties 1.0
  (windows 64 / 16), `output_type = "text"`. It was not evaluated on CVQA.
* Here: ported from that runner.
* Differs: `text_top_k` was 20 on the multiple-choice tasks and 5 on
  summarization in the paper's runs; it is 5 here. With a text temperature of 0
  the official sampler is expected to take the arg-max regardless of `top_k`; we
  did not verify this against the package source.
* The package does not report a finish reason. As in the paper's runner it is
  derived from the reply's token count when the tokenizer is reachable.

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

## Remaining differences and assumptions

* Requests are sent one at a time; the paper's runs used batching (Gemma 4) or
  several concurrent requests per server (all vLLM models).
* The Hugging Face checkpoints are loaded by name; the paper's runs used local
  copies of the same checkpoints.
* Library versions other than vLLM 0.13 are not pinned by this repository.
* Kimi-Audio `text_top_k` (see above).

## Not verified in this repository

No model adapter was executed against a real model, BERTScore was not re-run, and
C<sup>sum</sup> was not re-run with a real extractor. The request-building logic of
the OpenAI-compatible adapter (layout, padding, retry, image downscaling) is covered
by unit tests with a mocked server.
