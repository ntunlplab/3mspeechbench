#!/usr/bin/env python3
"""ASV gate: speaker similarity between synthesised clips and the speaker's reference clip.

The score is the cosine similarity of the L2-normalised speaker embeddings of a clip and
of the reference recording, from a w2v-BERT 2.0 speaker-verification model. The model is
loaded from a local checkout of its training repository (``--sv-repo``), with the
hyper-parameter file (``--sv-config``) and checkpoint (``--sv-ckpt``) of that release.
Audio is loaded at the sample rate of the configuration and truncated to its
``max_valid_dur`` when that is set.

There is no absolute similarity threshold. The regeneration gate is relative, per speaker:
the median similarity of the candidate clips must be at least the median similarity of
the original audio minus 0.03 (``speaker_gate_passes``), or, clip by clip, the median of
(candidate - the clip it replaces) must be at least -0.03 (``paired_gate_passes``).

Input ``--manifest``: JSONL with at least ``speaker`` and ``wav`` per line (the manifest of
the TTS scripts works). Output ``--out``: the same lines with ``cosine``.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path
from typing import Optional, Sequence

import config as C
from tts_common import read_jsonl, reference_clip, write_jsonl


class SpeakerVerifier:
    def __init__(self, repo: Path, config_yaml: Path, checkpoint: Path, device: str = "cuda"):
        import torch

        repo = Path(repo).resolve()
        for path in (repo, repo / "recipes" / "DeepASV",
                     repo / "deeplab" / "pretrained" / "audio2vector" / "module" / "transformers" / "src"):
            if path.exists():
                sys.path.insert(0, str(path))
        from deeplab.utils.fileio import load_audio, read_hyperyaml

        hparams = read_hyperyaml(path=str(config_yaml))
        model = hparams["modules"]["spk_model"]
        saved = torch.load(str(checkpoint), map_location="cpu", weights_only=False)["modules"]["spk_model"]
        state = model.state_dict()
        for key in state:
            if key in saved and state[key].shape == saved[key].shape:
                state[key] = saved[key]
        model.load_state_dict(state, strict=True)

        self._torch = torch
        self._load_audio = load_audio
        self._model = model.eval().to(device)
        self._device = device
        self.sample_rate = int(hparams.get("sample_rate", C.ASV_SAMPLE_RATE))
        max_dur = hparams.get("max_valid_dur")
        self._max_len = int(float(max_dur) * self.sample_rate) if max_dur is not None else None
        self._use_amp = bool(hparams.get("use_amp", False))

    def embed(self, wav: Path):
        """L2-normalised speaker embedding of one recording."""
        torch = self._torch
        signal = self._load_audio(str(wav), self.sample_rate)[0]
        if self._max_len:
            signal = signal[:self._max_len]
        audio = torch.from_numpy(signal).float().to(self._device)
        with torch.no_grad():
            if self._device.startswith("cuda"):
                dtype = torch.bfloat16 if self._use_amp else torch.float32
                with torch.autocast("cuda", dtype=dtype):
                    emb = self._model(audio).float()
            else:
                emb = self._model(audio).float()
        if emb.dim() == 2 and emb.size(0) == 1:
            emb = emb.squeeze(0)
        return torch.nn.functional.normalize(emb, p=2, dim=-1)

    def similarity(self, reference_emb, wav: Path) -> float:
        score = float(self._torch.nn.functional.cosine_similarity(
            reference_emb.unsqueeze(0), self.embed(wav).unsqueeze(0)).item())
        if not math.isfinite(score):
            raise ValueError(f"non-finite cosine score for {wav}")
        return score


def speaker_gate_passes(baseline_scores: Sequence[float], candidate_scores: Sequence[float],
                        max_drop: float = C.ASV_MAX_MEDIAN_DROP) -> bool:
    """median(candidates) >= median(replaced originals) - max_drop."""
    if not baseline_scores or not candidate_scores:
        raise ValueError("the speaker gate needs at least one baseline and one candidate score")
    return statistics.median(candidate_scores) >= statistics.median(baseline_scores) - max_drop


def paired_gate_passes(pairs: Sequence[tuple], max_drop: float = C.ASV_MAX_MEDIAN_DROP) -> bool:
    """median(candidate - original) >= -max_drop over ``(candidate score, score of the clip it replaces)``."""
    if not pairs:
        raise ValueError("the paired speaker gate needs at least one pair")
    return statistics.median(candidate - original for candidate, original in pairs) >= -max_drop


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sv-repo", type=Path, required=True,
                        help="checkout of the w2v-BERT 2.0 speaker-verification repository")
    parser.add_argument("--sv-config", type=Path, required=True, help="hyper-parameter YAML of the SV model")
    parser.add_argument("--sv-ckpt", type=Path, required=True, help="checkpoint of the SV model")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL with speaker and wav")
    parser.add_argument("--speakers-dir", type=Path, required=True,
                        help="directory with reference clips: <speakers-dir>/<lang>/<speaker>.wav")
    parser.add_argument("--lang", required=True, choices=sorted(C.LANGUAGES))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path,
                        help="scores (output of this script) of the audio the manifest clips would replace; "
                             "when given, the per-speaker gate decision is printed")
    parser.add_argument("--max-drop", type=float, default=C.ASV_MAX_MEDIAN_DROP)
    parser.add_argument("--device", default="cuda")
    add_model_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    verifier = SpeakerVerifier(args.sv_repo, args.sv_config, args.sv_ckpt, args.device)
    references: dict = {}
    scored = []
    for row in read_jsonl(args.manifest):
        speaker = str(row["speaker"])
        if speaker not in references:
            references[speaker] = verifier.embed(reference_clip(args.speakers_dir, args.lang, speaker))
        cosine: Optional[float]
        try:
            cosine = verifier.similarity(references[speaker], Path(row["wav"]))
        except Exception as exc:
            print(f"[error] {row['wav']}: {exc}")
            cosine = None
        scored.append({**row, "cosine": cosine})
    write_jsonl(args.out, scored)

    by_speaker: dict = {}
    for row in scored:
        if row["cosine"] is not None:
            by_speaker.setdefault(str(row["speaker"]), []).append(row["cosine"])
    baseline: dict = {}
    if args.baseline:
        for row in read_jsonl(args.baseline):
            if row.get("cosine") is not None:
                baseline.setdefault(str(row["speaker"]), []).append(row["cosine"])
    for speaker, scores in sorted(by_speaker.items()):
        line = f"[asv] speaker={speaker} clips={len(scores)} median={statistics.median(scores):.4f}"
        if speaker in baseline:
            verdict = speaker_gate_passes(baseline[speaker], scores, args.max_drop)
            line += f" baseline_median={statistics.median(baseline[speaker]):.4f} gate={'pass' if verdict else 'fail'}"
        print(line)


if __name__ == "__main__":
    main()
