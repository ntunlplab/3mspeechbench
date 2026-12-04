# Adding a model

A model is one class with one method. Everything else (data, prompts, resuming,
parsing, metrics) is shared.

## 1. Write the adapter

```python
# src/threem/models/my_model.py
from typing import Optional

from ..data import AudioClip
from .base import AudioLLM, temp_files


class MyModel(AudioLLM):
    supports_image = False     # True if the model can take the CVQA image
    needs_chunking = False     # True if long audio must be sent as fixed windows

    def __init__(self, name: str, checkpoint: str) -> None:
        super().__init__()
        import my_backend                      # heavy imports stay inside the class
        self.name = name
        self._model = my_backend.load(checkpoint)

    def generate(self, audio: AudioClip, prompt: str, image: Optional[bytes] = None) -> str:
        with temp_files(self.audio_parts(audio), ".wav") as wav_paths:
            text, finish_reason = self._model.chat(audio=wav_paths, text=prompt,
                                                   max_new_tokens=self.max_new_tokens,
                                                   temperature=0.0)
        self.last_finish_reason = finish_reason   # "stop" / "length" / None
        return text
```

What the driver gives you:

* `audio` — the complete spoken input (question and options, article, or dialogue).
  `audio.wav_bytes()` returns 16-bit WAV, `audio.decode()` a float32 array and its
  sample rate, and `self.audio_parts(audio)` the list of WAV windows (a single
  element unless `needs_chunking` is set).
* `prompt` — the text instruction of the task (`src/threem/prompts.py`). Do not change it
  per model if you want numbers comparable with the leaderboard.
* `image` — encoded image bytes for `cvqa`, otherwise `None`.
* `self.max_new_tokens` — 8,192 for multiple choice, 256 for summarization.
* `self.chunk_seconds` — window length when `needs_chunking` is set (25 s for multiple
  choice, 29 s for summarization).

Use greedy decoding (temperature 0). Consistency is measured across speakers, so
sampling noise would be counted as inconsistency.

## 2. Register it

```python
# src/threem/models/__init__.py
def _my_model(name, checkpoint, **kwargs):
    from .my_model import MyModel
    return MyModel(name, checkpoint, **kwargs)

MODELS["my-model"] = ModelSpec("My Model 7B", "org/my-model-7b", False, "Transformers", _my_model)
```

If your model is served behind an OpenAI-compatible endpoint that accepts
`input_audio` parts, you do not need a new class:

```python
MODELS["my-model"] = ModelSpec("My Model 7B", "org/my-model-7b", True, "OpenAI-compatible endpoint",
                               _openai_compat("org/my-model-7b", supports_image=True))
```

and run with `--base-url http://127.0.0.1:8000/v1`.

## 3. Run and score

```bash
python -m threem.infer.mcqa --dataset global_mmlu --lang en --model my-model --limit 20   # smoke test
scripts/run_mcqa.sh my-model global_mmlu --subset paper
scripts/run_mcqa.sh my-model cvqa                       # only if supports_image
scripts/run_summarization.sh my-model crosssum --subset paper
scripts/run_summarization.sh my-model samsum --subset paper
```

`--subset paper` evaluates the items used for the leaderboard (see `docs/metrics.md`).

## 4. Submit to the leaderboard

Add `--csv my_model.csv` to the `python -m threem.metrics` calls to collect your scores
in the format of `docs/leaderboard.csv` (`model,dataset,language,metric,value`), append
the rows to that file, run `python scripts/render_leaderboard.py`, and open a pull
request that describes the checkpoint, the serving stack and any deviation from the
default prompts or decoding settings.

## The adapters in this repository

| Name | Checkpoint | Back-end | Image | Chunked audio |
|---|---|---|---|---|
| `qwen3-omni` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | vLLM, in-process | yes | no |
| `voxtral-small` | `mistralai/Voxtral-Small-24B-2507` | vLLM server + `mistral_common` | no | no |
| `voxtral-mini` | `mistralai/Voxtral-Mini-3B-2507` | vLLM server + `mistral_common` | no | no |
| `gemma-4-e4b`, `gemma-4-e2b` | `google/gemma-4-E4B-it`, `google/gemma-4-E2B-it` | Transformers | yes | yes |
| `gemma-3n-e4b`, `gemma-3n-e2b` | `google/gemma-3n-E4B-it`, `google/gemma-3n-E2B-it` | vLLM server (OpenAI-compatible API) | yes | yes |
| `kimi-audio` | `moonshotai/Kimi-Audio-7B-Instruct` | official inference code | no | no |
| `phi-4-mm` | `microsoft/Phi-4-multimodal-instruct` | vLLM server (OpenAI-compatible API) | yes | yes |

How each adapter relates to the paper's runs, including what is known about the
serving setup and what is an assumption, is in [`reproduction.md`](reproduction.md).
