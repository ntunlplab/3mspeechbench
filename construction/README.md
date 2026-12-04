# Construction pipeline

Reference implementation of how the 3MSpeechBench audio was built: four text benchmarks
(Global MMLU, CVQA, CrossSum, SAMSum) are synthesised as speech with cloned voices, and
every clip is checked with two ASR systems and a speaker-verification model. Clips that
fail are regenerated.

**This is a cleaned port of the production scripts. It was not re-executed end to end.**
Only the pure-Python scoring code was run (`python asr_metrics.py --selftest`, and a
comparison with stored scores of released clips, see [Scoring profiles](#scoring-profiles));
the GPU stages were checked for syntax and `--help` only. See
[Differences from the pipeline used for the release](#differences-from-the-pipeline-used-for-the-release).

**Speaker reference recordings are not distributed**, here or anywhere else in this
project. To run the pipeline you supply your own reference clips, recorded or licensed
with the speakers' consent for voice cloning.

## Pipeline

```
prepare text ──> TTS ──> assemble ──> ASR gate ──> ASV gate ──> regenerate failures
 (your JSONL)   tts_*.py  assemble_mcqa.py  asr_gate.py  asv_gate.py   regenerate.py
                          tts_dialogue.py mix
```

| Stage | Script | What it does |
|---|---|---|
| Configuration | `config.py` | Language table, pause lengths, segment limits, thresholds, generation defaults. |
| TTS helpers | `tts_common.py` | Text splitting, seeding, Chatterbox loading and generation, WAV writing. |
| TTS, multiple choice | `tts_mcqa.py` | Question and each option as separate clips per speaker, plus the five cue phrases. |
| TTS, long text | `tts_article.py` | Article split at punctuation, synthesised segment by segment, joined. |
| TTS, dialogue | `tts_dialogue.py synth` / `mix` | Every turn read by every speaker; dialogues assembled for all male x female pairings. |
| Assembly | `assemble_mcqa.py` | Cue phrases + question + options with pauses into one prompt WAV. |
| Scoring | `text_norm.py`, `ko_translit.py`, `asr_metrics.py` | Normalisation and scoring profiles, WER/CER, two-system merge, item error. Pure Python. |
| ASR gate | `asr_gate.py` | Transcribe with Qwen3-ASR and Omnilingual ASR, score under the dataset's profile, flag items. |
| ASV gate | `asv_gate.py` | Cosine similarity to the speaker's reference clip; relative per-speaker gate. |
| Regeneration | `regenerate.py` | Retry flagged items with fixed-seed recipes, re-validate, promote. |

Run the scripts from this directory (they import each other as plain modules).

## External models and environments

| Purpose | Model | Notes |
|---|---|---|
| TTS | Chatterbox 0.1.4 | English checkpoint for English, Chatterbox Multilingual for all other languages. |
| ASR 1 | Qwen3-ASR (`Qwen/Qwen3-ASR-1.7B`) | bfloat16, language passed by name. |
| ASR 2 | Omnilingual ASR (`omniASR_LLM_Unlimited_7B_v2`) | language code always passed (e.g. `hin_Deva`). |
| ASV | a w2v-BERT 2.0 speaker-verification model | loaded from a checkout of its repository plus its YAML and checkpoint. |

In production each of these ran in its own conda environment. `regenerate.py` loads all
of them in one process, which needs an environment where they coexist (or a split into
services, as in production).

## Input formats

```
tts_mcqa.py      {"id": "12", "subject": "astronomy", "question": "...", "options": ["..", "..", "..", ".."]}
tts_article.py   {"id": "...", "text": "..."}
tts_dialogue.py  {"dialogue_id": "...", "id": "<dialogue_id>_<turn index>", "gender": "male|female", "text": "..."}
```

Preparing these files from the source datasets (`CohereLabs/Global-MMLU`, CVQA, CrossSum,
SAMSum) is not part of this directory. For SAMSum the release keeps dialogues with
exactly one male and one female participant and merges consecutive utterances of the
same participant into one turn.

Reference clips: `<speakers-dir>/<lang>/<speaker>.wav`, `<lang>` being the ISO code.

## Directory layout produced

```
<out>/<speaker>/_cues/{question,a,b,c,d}.wav                       tts_mcqa.py
<out>/<speaker>/<subject>/<id>/{question_description,option_a..d}.wav
<out>/<speaker>/<subject>/<id>/prompt.wav                          assemble_mcqa.py
<out>/<speaker>/<id>/<id>.wav                                      tts_article.py
<turns-dir>/<dialogue_id>/turns/<NN>/<speaker>.wav                 tts_dialogue.py synth
<out>/<dialogue_id>/<mix_id>/{full.wav,build.json}                 tts_dialogue.py mix
<work-dir>/{candidates/,backups/,results.jsonl}                    regenerate.py
```

## Example

```bash
python tts_mcqa.py --items mmlu_en.jsonl --speakers-dir speakers --lang en --speaker 1,2 \
    --out tts/mmlu/en --manifest manifests/mmlu_en.jsonl
python assemble_mcqa.py --tts-dir tts/mmlu/en --speaker 1,2

python tts_article.py --items crosssum_es.jsonl --speakers-dir speakers --lang es --speaker 1 \
    --out tts/crosssum/es --manifest manifests/crosssum_es.jsonl

python tts_dialogue.py synth --turns samsum.jsonl --turns-dir tts/samsum/turns \
    --speakers 1,2,3,4,5,6,7,8,9,10 --speakers-dir speakers --manifest manifests/samsum.jsonl
python tts_dialogue.py mix --turns samsum.jsonl --turns-dir tts/samsum/turns \
    --male-speakers 1,2,3,4,5 --female-speakers 6,7,8,9,10 --out tts/samsum/dialogues

python asr_gate.py --manifest manifests/mmlu_en.jsonl --dataset global_mmlu \
    --out-segments qc/mmlu_en.segments.jsonl --out-items qc/mmlu_en.items.jsonl
python asv_gate.py --manifest manifests/mmlu_en.jsonl --speakers-dir speakers --lang en \
    --out qc/mmlu_en.asv.jsonl --sv-repo SV_REPO --sv-config SV_REPO/train.yaml --sv-ckpt SV.pth
python regenerate.py --items qc/mmlu_en.items.jsonl --speakers-dir speakers --lang en --speaker 1 \
    --dataset global_mmlu --work-dir regen/mmlu_en_1 --sv-repo SV_REPO --sv-config SV_REPO/train.yaml \
    --sv-ckpt SV.pth --promote

python asr_gate.py --manifest manifests/samsum.jsonl --dataset samsum \
    --out-segments qc/samsum.turns.jsonl --out-items qc/samsum.items.jsonl \
    --turns samsum.jsonl --male-speakers 1,2,3,4,5 --female-speakers 6,7,8,9,10 --out-mixes qc/samsum.mixes.jsonl
```

All scripts skip outputs that already exist, so a stopped run is resumed by running the
same command again.

## Parameters

All values are defined in `config.py`.

### Synthesis

| Parameter | Value |
|---|---|
| First-pass sampling | temperature 0.8, guidance weight 0.5, exaggeration 0.5, repetition penalty 1.2, min-p 0.05, top-p 1.0, no fixed seed |
| Dialogue turns | a turn that is a single segment (most turns): guidance weight 0.3; a longer turn: 0.5 for every segment; temperature 0.8 and exaggeration 0.5 in both cases |
| Speaker conditioning | the speaker's full reference clip, exaggeration 0.5 |
| Cue phrases | "Question", "Option A" ... "Option D", in English for every language; temperature 0.1, not split |
| Segment limit | 60 characters for questions and options, 100 for articles and dialogue turns |
| Silence between segments of a clip | 5 ms for questions and options, 0.1 s for articles and dialogue turns |
| Short text | a clip text of at most 2 characters (an empty text included), or a segment of at most 3, is wrapped in double quotes |
| Output | 24 kHz (Chatterbox output rate) |

Text splitting (`tts_common.split_text`): whitespace before punctuation is removed; the
text is cut after each of `。 ！ ， ？ 、 , . ! ? ； ; : ：` and newline; pieces are packed
greedily into segments up to the limit; a piece longer than the limit is cut at spaces,
or at fixed offsets if it has none.

### Assembly

| Parameter | Value |
|---|---|
| Multiple-choice prompt | "Question" + question + 0.5 s, then for each option: cue + 0.5 s + option + 0.5 s |
| Option order | original order only |
| Dialogue | each turn followed by 0.1 s of silence; pairings ordered male-major, `mix_id` from 1; a dialogue is mixed only when every listed speaker has a clip for each of its turns |
| Format | mono 16 kHz WAV, no loudness normalisation |
| Optional fixed-length parts | 25 s (multiple choice, only for prompts longer than 25 s), 29 s (dialogue) |

### ASR gate

| Parameter | Value |
|---|---|
| Metric | CER for Chinese, Japanese, Korean; WER for English, Spanish, French, German, Italian, Portuguese, Hindi |
| Japanese CER | on the hiragana reading (pykakasi), so kanji/kana spelling differences are not errors |
| Clip error | the lower of the two systems' errors (Qwen3-ASR on ties); a single available transcript is used as it is |
| Item error | sum(error x reference length) / sum(reference length) over the clips of the item |
| Flagged | item error >= 0.1, or a system returned no transcript |

Base normalisation (`text_norm.py`, profile `unified_sym_num`), applied identically to
reference and transcript: digits/`$`/`%` to words (English), `%` and unit symbols
(Korean), decimal point and `%` (Chinese); NFKC and lower-casing; Chinese and Sino-Korean
number words to digits; punctuation to spaces (word-scored languages) or removed with all
whitespace (character-scored languages).

Two properties of this normalisation are kept as they were in production and are worth
knowing: (1) Devanagari vowel signs and the virama are not "word characters" for
Python's `re`, so in Hindi they act as separators and WER is computed on the resulting
fragments, for reference and transcript alike; (2) the basic Sino-Korean number rule also
rewrites ordinary syllables that happen to be number words (e.g. 이, 사). Both apply
symmetrically, so a correct reading still scores 0.

#### Scoring profiles

The released `asr_error` was computed under a profile that depends on dataset and language
(`config.RELEASE_PROFILE`). `asr_gate.py --dataset ...` and `regenerate.py --dataset ...`
select it; `--profile` overrides it.

| Dataset | Language | Release profile | In this code |
|---|---|---|---|
| Global MMLU | en | `unified_sym_num` | yes |
| Global MMLU | zh | `unified_sym_num_zh_phonetic` | yes (see note 1) |
| Global MMLU | ja | `unified_sym_num_ja` | yes (see note 1) |
| Global MMLU | ko | `unified_sym_num_ko_v2+translit` | yes |
| Global MMLU | es, fr, de, it, pt, hi | `unified_sym_num_<lang>` | no: scored with `unified_sym_num` |
| CVQA | zh | `unified_sym_num_zh_phonetic` | yes (see note 1) |
| CVQA | ja | `unified_sym_num_ja` | yes (see note 1) |
| CVQA | ko | `unified_sym_num_ko_v2` | yes |
| CVQA | en / es / pt / hi | `unified_sym_num_cvqa_v2` / `_cvqa_es` / `_cvqa_pt` / `_cvqa_hi` | no: scored with `unified_sym_num` |
| CrossSum | en, es, fr, pt, hi, ko | `unified_sym_num` | yes |
| CrossSum | zh | `unified_sym_num_zhph` | yes |
| CrossSum | ja | `unified_sym_num_jasrc` | yes |
| SAMSum | en | `unified_sym_num_samsum_v2` | no: scored with `unified_sym_num` |

What the profiles add to the base normalisation:

| Profile | Addition |
|---|---|
| `_zh_phonetic` | CER on the letters of the tonal pinyin (homophones are not errors); section-aware Chinese numeral parser |
| `_zhph` | CER on tonal pinyin syllables, one token per character; every written form of a number canonicalised first (2016 / 二零一六, 1000万 / 一千万, 17.4% / 百分之十七点四) |
| `_ja` | before the kana reading: parenthesised Latin glosses dropped, `%`, decimals, fractions and kanji numerals unified |
| `_jasrc` | a trailing "(English article ...)" source note is dropped from both sides |
| `_ko_v2` | section-aware Sino-Korean numeral parser with decimals, minus and fractions; parenthesised Latin glosses dropped; vowels pronounced alike merged |
| `+translit` | `ko_translit.py`: a Latin-script term that the recogniser wrote in Hangul is forgiven when the Hangul sounds like it; a dropped gloss is optional (scored with and without, lower wins); the clip weight stays the reference length under the base profile |

The profiles marked "no" were defined only on the compute cluster that produced the
release and were not available to this port. They add language-specific number words
(and, for SAMSum, chat shorthand); the fallback is stricter, so errors computed here for
those rows are usually higher than the released values.

Note 1: the definitions ported for `_zh_phonetic` and `_ja` are the latest copies
available to this port. Part of the released Global MMLU values for these two languages
was computed with a later revision of the same profile (it reads digits out in Japanese
and treats `%` differently in Chinese), so a minority of rows with numbers do not
reproduce.

Unit and merge rule behind the released value:

| Dataset | Scored clip | Released unit | Systems | Clip weight inside the unit |
|---|---|---|---|---|
| Global MMLU | question, option A-D | question (5 clips) | Qwen3-ASR + Omnilingual | reference length counted for the Qwen3-ASR transcript, whichever system wins |
| CVQA | question, option A-D | question (5 clips) | Qwen3-ASR + Omnilingual | reference length counted for the winning transcript |
| CrossSum | whole article | article (1 clip) | Qwen3-ASR + Omnilingual | - |
| SAMSum | turn, as read by each speaker | dialogue x pairing | Qwen3-ASR only | reference length of the turn; each turn contributes the clip of the voice that reads it in the pairing; turns with an empty reference are left out |

Check against the release (run once for this port, CPU only): reference/transcript pairs
of released clips were re-scored with this code and compared with the stored value
(tolerance 1e-6; samples of up to 3,000 clips per language for Global MMLU and SAMSum,
750-850 articles per language for CrossSum, half of each sample taken from clips with a
non-zero error).

| Dataset | Language | Reproduced |
|---|---|---|
| Global MMLU | en | 3000 / 3000 |
| Global MMLU | ko | 3000 / 3000 |
| Global MMLU | zh | 2983 / 3000 |
| Global MMLU | ja | 2577 / 3000 |
| Global MMLU | es, fr, de, it, pt, hi (fallback profile) | 2603, 2702, 2726, 2684, 2647, 2690 / 3000 |
| CrossSum | en, zh, ja, ko, es, fr, pt, hi | all sampled articles (849, 776, 750, 750, 827, 761, 760, 751) |
| SAMSum | en (fallback profile) | 2397 / 2888 |
| CVQA | all | not checked: no clip-level release scores with transcripts were available |

### ASV gate

The score is the cosine similarity between the speaker embeddings of a clip and of the
speaker's reference clip. There is no absolute threshold: in regeneration, the median
similarity of a speaker's candidates must be at least the median similarity of the
audio they replace minus 0.03.

### Regeneration

| Parameter | Value |
|---|---|
| Recipes (`default`) | temperature 0.3 / guidance 0.5, then temperature 0.1 / guidance 0.3; exaggeration 0.5, 100-character segments |
| Recipes (`resample`) | temperature 0.8 / guidance 0.5, then temperature 0.8 / guidance 0.3 |
| Seed | first 4 bytes of SHA-256 over run id, speaker, item, clip and recipe |
| Search depth | items with an original error below 0.15 get the first recipe only |
| Text | digits, `$`, `%` written out as words before synthesis |
| A candidate set passes when | every ASR system of the dataset returned a transcript, item error < 0.1 and < the original item error |
| Speaker gate | median similarity of candidates >= median of the originals - 0.03 |
| Without a passing candidate | the original audio is kept |

## Differences from the pipeline used for the release

- **Not re-executed.** This port was written from the production scripts and checked by
  compilation, `--help` and the scoring self-test only.
- **Orchestration removed.** Supervisors, task manifests with file locks, heartbeats,
  telemetry, sharding and append-only event ledgers with checksums are replaced by
  "skip if the output exists" and one results file per stage. In production the TTS
  generator, the two ASR systems and the ASV model ran as separate worker processes.
- **Scoring profiles.** The profiles of Global MMLU in Spanish, French, German, Italian,
  Portuguese and Hindi, of CVQA in English, Spanish, Portuguese and Hindi, and of SAMSum
  are not included (see [Scoring profiles](#scoring-profiles)); those rows are scored with
  the base profile. For Chinese and Japanese Global MMLU a later revision of the profile
  was used for part of the release.
- **Finalisation.** The released values pool every transcript ever produced for the
  installed audio (several ASR passes, regeneration ledgers) and take the lowest error per
  clip. `asr_gate.py` scores one transcript per system.
- **Text verbalisation before regeneration.** Only the generic rule is ported (the
  scorer's symbol expansion, i.e. English digits/`$`/`%` and Korean/Chinese symbols).
  The dedicated Korean, Japanese and Chinese number verbalisers are not.
- **Decoder change for Chinese, Japanese and Korean.** In regeneration the release
  restricted a stopping heuristic of the Chatterbox decoder (stop on a repeated speech
  token) to the point where the whole text had been read. That is a patch to Chatterbox
  itself and is not included.
- **Alternative reference segments.** For part of CrossSum, two shorter reference
  segments cut from the same recording were tried after the two recipes. Not ported.
- **Candidate selection.** Production kept every validated candidate in a ledger and,
  when an item had several passing candidate sets, promoted the one with the lowest
  error (ties: higher speaker similarity). This port stops at the first passing set.
- **Speaker-gate baseline.** The baseline here is the median similarity of the original
  clips of all flagged items of the speaker.
- **Segment silence in regeneration.** `regenerate.py` joins the segments of a candidate
  with the silence of the first pass for that dataset.
- **Dialogue turns and the 25 pairings.** `tts_dialogue.py` takes the speaker lists as
  arguments; the release used five male and five female speakers.
- **File names.** The assembled prompt is `prompt.wav` (and `prompt_part_<k>.wav`);
  speaker ids, subjects and item ids are whatever your input files use.
- **Optional ASR aids.** `--pad-silence` and `--mcqa-context` in `asr_gate.py` reproduce
  two opt-in aids for very short option clips; both are off by default.
- **Item selection.** Sampling of Global MMLU questions and other dataset preparation
  are outside this directory.
