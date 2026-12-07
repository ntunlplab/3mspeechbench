"""Adapter logic that can be checked without a model or a server."""
import io
import json
import unittest
from unittest import mock

from threem import config, parsing
from threem.data import AudioClip
from threem.metrics.__main__ import is_empty_reply, score_summarization
from threem.models import MODELS, get_model

try:
    import numpy as np
    import soundfile as sf
except ImportError:                                    # the data extra is not installed
    np = sf = None


def clip(seconds: float, rate: int = 16000) -> "AudioClip":
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(round(seconds * rate)), dtype="float32"), rate, format="FLAC")
    return AudioClip(buffer.getvalue())


class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body
        self.text = body if isinstance(body, str) else json.dumps(body)

    def json(self):
        return self._body


OK = {"choices": [{"message": {"content": "Answer: B"}, "finish_reason": "stop"}]}


@unittest.skipIf(sf is None, "soundfile / numpy not installed")
class ChunkingTest(unittest.TestCase):
    def test_trailing_sliver_is_dropped(self):
        self.assertEqual(len(clip(50.18).wav_chunks(25.0)), 2)       # 0.18 s tail
        self.assertEqual(len(clip(50.5).wav_chunks(25.0)), 3)
        self.assertEqual(len(clip(10.0).wav_chunks(25.0)), 1)
        self.assertEqual(config.MIN_CHUNK_SECONDS, 0.2)


@unittest.skipIf(sf is None, "soundfile / numpy not installed")
class OpenAICompatTest(unittest.TestCase):
    def run_model(self, name, responses, seconds=60.0, image=None, env=None):
        sent = []

        def post(url, headers=None, json=None, timeout=None):
            sent.append(json)
            return responses[min(len(sent), len(responses)) - 1]

        with mock.patch.dict("os.environ", env or {}, clear=False), mock.patch("requests.post", post):
            model = get_model(name, base_url="http://localhost:1/v1")
            model.chunk_seconds = 25.0
            reply = model.generate(clip(seconds), "prompt", image=image)
        return model, reply, sent

    def audio_count(self, payload):
        return sum(part["type"] == "input_audio" for part in payload["messages"][0]["content"])

    def test_request_layout(self):
        model, reply, sent = self.run_model("gemma-3n-e4b", [FakeResponse(200, OK)], image=b"\xff\xd8fake")
        self.assertEqual(reply, "Answer: B")
        self.assertEqual([part["type"] for part in sent[0]["messages"][0]["content"]],
                         ["image_url", "input_audio", "input_audio", "input_audio", "text"])
        self.assertEqual((sent[0]["temperature"], sent[0]["max_tokens"]), (0, 8192))

    def test_failed_request_retries_with_the_whole_recording(self):
        error = FakeResponse(500, "EngineCore encountered an issue")
        with mock.patch("requests.get", lambda url, timeout=None: FakeResponse(200, {})):
            model, reply, sent = self.run_model("gemma-3n-e4b", [error, FakeResponse(200, OK)])
        self.assertEqual([self.audio_count(p) for p in sent], [3, 1])
        self.assertEqual((reply, model.last_audio_fallback), ("Answer: B", "full_audio"))
        self.assertEqual(sent[0]["top_p"], 1.0)
        with mock.patch("requests.get", lambda url, timeout=None: FakeResponse(200, {})):
            with self.assertRaises(RuntimeError):
                self.run_model("gemma-3n-e4b", [error, error])

    def test_served_model_names_and_padding(self):
        env = {"THREEM_SERVED_MODEL": "speech", "THREEM_SERVED_MODEL_IMAGE": "vision",
               "THREEM_PAD_AUDIO_SECONDS": "29"}
        with mock.patch("threem.models.openai_compat.downscale_image", lambda image, side: image):
            _, _, sent = self.run_model("phi-4-mm", [FakeResponse(200, OK)], seconds=30.0, env=env)
            _, _, with_image = self.run_model("phi-4-mm", [FakeResponse(200, OK)], seconds=30.0,
                                              image=b"\xff\xd8fake", env=env)
        self.assertEqual((sent[0]["model"], with_image[0]["model"]), ("speech", "vision"))
        self.assertEqual(self.durations(sent[0]), [29.0, 29.0])      # 25 s + 5 s windows, both padded
        # a window longer than the target sets the common length; a single clip is padded too
        _, _, long_windows = self.run_model("gemma-3n-e4b", [FakeResponse(200, OK)], seconds=40.0,
                                            env={"THREEM_PAD_AUDIO_SECONDS": "20"})
        self.assertEqual(self.durations(long_windows[0]), [25.0, 25.0])
        _, _, single = self.run_model("gemma-3n-e4b", [FakeResponse(200, OK)], seconds=10.0,
                                      env={"THREEM_PAD_AUDIO_SECONDS": "29"})
        self.assertEqual(self.durations(single[0]), [29.0])

    def durations(self, payload):
        import base64
        out = []
        for part in payload["messages"][0]["content"]:
            if part["type"] == "input_audio":
                info = sf.info(io.BytesIO(base64.b64decode(part["input_audio"]["data"])))
                out.append(round(info.frames / info.samplerate, 3))
        return out

    def test_image_downscale(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("pillow not installed")
        from threem.models.openai_compat import downscale_image
        buffer = io.BytesIO()
        Image.new("RGB", (4000, 2000), "white").save(buffer, format="PNG")
        small = Image.open(io.BytesIO(downscale_image(buffer.getvalue(), 1344)))
        self.assertEqual((small.size, small.format), ((1344, 672), "JPEG"))
        tiny = io.BytesIO()
        Image.new("RGB", (100, 50), "white").save(tiny, format="PNG")
        self.assertEqual(downscale_image(tiny.getvalue(), 1344), tiny.getvalue())


class EmptyReplyTest(unittest.TestCase):
    def test_placeholder_counts_as_no_answer(self):
        for text in ("", None, parsing.NO_TEXT_OUTPUT):
            self.assertTrue(is_empty_reply(text))
            self.assertIsNone(parsing.parse_mcqa_response(text)[0])
            self.assertIsNone(parsing.parse_mcqa_answer_v1(text)[0])
        self.assertFalse(is_empty_reply("A summary."))

    def test_summarization_scores_with_an_empty_reply(self):
        records = [{"id": "1", "realisation": "a", "summary": "the cat sat", "reference": "the cat sat"},
                   {"id": "1", "realisation": "b", "summary": parsing.NO_TEXT_OUTPUT, "reference": "the cat sat"}]
        out = score_summarization(records, "crosssum", "en", ["rouge"], cache_dir=None, device=None)
        self.assertEqual((out["n_rows"], out["n_empty"]), (2, 1))
        self.assertAlmostEqual(out["rouge1"], 100.0)                 # the empty row is left out, as in the paper's script
        with mock.patch("threem.metrics.bertscore.bertscore_f1", lambda c, r, device=None: [0.9] * len(c)):
            out = score_summarization(records, "crosssum", "en", ["bertscore"], cache_dir=None, device=None)
        self.assertAlmostEqual(out["bertscore"], 45.0)               # the empty row counts as 0


class RegistryTest(unittest.TestCase):
    def test_backends(self):
        self.assertEqual(len(MODELS), 9)
        self.assertFalse(MODELS["kimi-audio"].supports_image)


if __name__ == "__main__":
    unittest.main()
