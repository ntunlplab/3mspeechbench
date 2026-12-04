# Metrics

Every task is scored twice: **performance** (is the output right?) and **consistency**
(does the model give the same output when only the speaker changes?).

| Task | Performance | Consistency |
|---|---|---|
| Multiple-choice QA (`global_mmlu`, `cvqa`) | Accuracy | C<sup>qa</sup>, pairwise answer agreement |
| Summarization (`crosssum`, `samsum`) | BERTScore F1 (ROUGE-1/2/L also reported) | C<sup>sum</sup>, Jaccard over aligned content units |

All scores are percentages. A language score is computed on the rows of that
language; the `average` row is the unweighted mean over the languages of the task.

```bash
python -m threem.metrics --dataset global_mmlu --model voxtral-mini
python -m threem.metrics --dataset crosssum --model voxtral-mini --metrics bertscore,rouge,csum
```

## Answer parsing (multiple choice)

`src/threem/parsing.py`. The prompt asks for a last line `Answer: X`.

* **`global_mmlu`** uses the rule-based parser of the paper (`parse_mcqa_answer`,
  `PARSER_VERSION = 3`; internally "parser v2" plus English option-text matching).
  Rules are tried in order and the last match of a rule wins: `[[X]]`, `\boxed{X}`,
  an `Answer: X` line (with localized keywords), "the answer is X", "correct option
  X", a single mentioned option, a leading letter, `[X]`, a trailing letter, and
  finally a reply that quotes exactly one option's text (in the question's language
  after an answer keyword, or the English wording of a non-English item). Multi-letter
  answers (`Answer: B, C`) and replies cut off at the output-token limit are unparsed.
* **`cvqa`** uses the earlier parser (`parse_mcqa_answer_v1`), because the paper's
  Spoken CVQA numbers were produced with it. `--parser v3` applies the newer parser
  instead; the two are not directly comparable.

An unparsed reply is not an answer: it is excluded from the accuracy denominator and
from the answer counts of C<sup>qa</sup>.

## Accuracy

`src/threem/metrics/mcqa.py::accuracy` — correct answers divided by validly parsed
answers, pooled over all rows (items × speakers) of a language. The CLI also prints
`accuracy_all` (unparsed counted as wrong) and `unparsed_rate`.

## C<sup>qa</sup>

`src/threem/metrics/mcqa.py::consistency`. For item *i* with *n<sub>ik</sub>* valid answers for
option *k* and *m<sub>i</sub>* = Σ<sub>k</sub> *n<sub>ik</sub>*:

    C^qa_i = Σ_k n_ik (n_ik − 1) / (m_i (m_i − 1))

This is the probability that two speakers drawn at random receive the same answer:
25% for uniform guessing over four options, 100% for a fully consistent model. It does
not depend on whether the answer is correct. Items with fewer than two valid answers
are undefined and left out; C<sup>qa</sup> is 100 × the mean over the remaining items.

Worked example (10 speakers, answers A×7, B×2, C×1): (7·6 + 2·1 + 0) / (10·9) = 44/90 = 48.9%.

## BERTScore

`src/threem/metrics/bertscore.py` — `bert-score` with `xlm-roberta-large`, package defaults
(no IDF weighting, no baseline rescaling), F1 of each generated summary against the
reference summary, averaged over all rows of a language.

## ROUGE

`src/threem/metrics/rouge.py` — ROUGE-1, ROUGE-2 and ROUGE-L F1 with a multilingual
tokenizer (lower-cased runs of letters / marks / digits; Chinese, Japanese and Korean
characters are single tokens), no stemming, averaged over all rows.

## C<sup>sum</sup>

`src/threem/metrics/csum.py`. For the *N* summaries of an item (10 speakers; 25 voice pairs
for SAMSum):

1. **Unit extraction.** An LLM extracts named entities (`PER|ORG|GPE|LOC|MISC`), temporal
   and numerical expressions (`TIME|NUM`) and atomic propositions (predicate, two
   arguments, negation) from each summary, three summaries per request, at most 10 / 10 / 8
   units per summary. Every value must be an exact substring of the summary; values
   that are not are dropped.
2. **Alignment.** Per unit type, the union of the item's units is sent to the LLM, which
   maps surface variants of one concept to a canonical unit string. The mapping is
   applied to the unit sets of all summaries.
3. **Score.** With aligned unit sets *U<sub>i,t</sub>*,

       C^sum_i = mean over summary pairs (t, t') of |U_i,t ∩ U_i,t'| / |U_i,t ∪ U_i,t'|

   Pairs whose two sets are both empty are skipped. C<sup>sum</sup> is 100 × the mean over
   items. Only items with all *N* summaries extracted and aligned are scored.

The paper used **Ministral-3-14B-Instruct-2512** served by vLLM (temperature 0) for both
LLM steps. Configure any OpenAI-compatible endpoint:

```bash
export THREEM_EXTRACTOR_BASE_URL=http://127.0.0.1:8011/v1
export THREEM_EXTRACTOR_MODEL=Ministral-3-14B        # served model name
export THREEM_EXTRACTOR_API_KEY=EMPTY                # if the endpoint needs one
python -m threem.metrics --dataset crosssum --model voxtral-mini --metrics csum
```

Extraction and alignment results are cached under `outputs/_csum/…`; failed requests
are not cached, so re-running the command retries them.

## Evaluation subset of the paper

The release contains every synthesized item; the paper's tables (and
`docs/leaderboard.csv`) were computed on a subset. `--subset paper` (inference and
metrics) selects it; the id lists are in `src/threem/resources/paper_subset.json`.

| Dataset | Released items | Evaluated in the paper |
|---|---|---|
| `global_mmlu` | 1,969 per language | 1,000 per language (500 culturally sensitive + 500 culturally agnostic) |
| `cvqa` | 7,118 | all |
| `crosssum` | 6,148 | up to 300 per language (2,173 in total) |
| `samsum` | 4,437 dialogues | 300 dialogues × 25 voice pairs |

## What was checked, and known gaps

Checked against the data behind the paper's tables:

* accuracy and C<sup>qa</sup>: the functions reproduce the per-language and average values of
  `docs/leaderboard.csv` exactly for three models on `global_mmlu` and two on `cvqa`
  (98 table cells), given the parsed answers of the paper's runs;
* ROUGE: exact on 15 cells; the C<sup>sum</sup> scoring step: exact on two model × language
  cells, given the aligned units of the paper's run;
* the `global_mmlu` parser returns the stored parse for 1,173 of 1,200 sampled raw
  replies; the remaining 27 are option-text matches (25 English, 2 same-language),
  which need the item's option texts, and those were not stored with the sampled replies.

Not reproduced end to end, and possible sources of small differences:

* **C<sup>sum</sup> extraction and alignment were not re-run.** Prompts, limits, retry
  rules and the response-parsing logic are ported from the code of the paper's run,
  but LLM outputs depend on the served model build. In the paper's run the summary
  ids inside an extraction request were running row numbers of a results table; here
  they are row numbers within the language's record file. The extraction passes
  follow the paper's schedule (three passes at temperature 0, then one at 0.1 for
  the summaries still failing; `--csum-extract-temperatures`); in the paper's run a
  small number of items remained unscored (about 0.5% of groups).
* **BERTScore was not re-run** here; the wrapper calls `bert-score` with the paper's
  arguments.
* **Parser for CVQA.** The paper used the earlier parser for CVQA and the newer one
  for Global MMLU; the default (`--parser auto`) follows that.
* **Truncation.** Replies that hit the token limit are unparsed for `global_mmlu`
  when the adapter reports a finish reason; the Kimi-Audio API does not report one.
* **Audio format.** The paper's runs read WAV files; the release stores the same
  audio as 16-bit FLAC, and the adapters decode it back to 16-bit WAV. Windows for
  chunking models are cut at the same fixed lengths (25 s for multiple choice, 29 s
  for articles and dialogues) as in the paper's runs.

Model-side differences are listed in [`reproduction.md`](reproduction.md).
