"""C^sum: speaker consistency of summaries (mean pairwise Jaccard of aligned content units).

For the N summaries of one item (10 speakers, or 25 voice pairs for SAMSum):

1. **Extraction.** An LLM extracts, from every summary, named entities, temporal /
   numerical expressions and atomic propositions. Every extracted value must be an
   exact substring of the summary (span copy); values that are not are dropped.
2. **Alignment.** Per unit type, the union of the item's unit strings is sent to
   the LLM, which maps surface variants of the same concept to one canonical
   string. The mapping is applied to every summary's unit set.
3. **Scoring.** ``C^sum_i`` is the mean Jaccard similarity of the aligned unit sets
   over all summary pairs (pairs where both sets are empty are skipped).
   The reported score is ``100 x`` the mean over items.

The paper used Ministral-3-14B-Instruct-2512 served by vLLM for both LLM steps.
The endpoint is any OpenAI-compatible ``/chat/completions`` server, configured with
``THREEM_EXTRACTOR_BASE_URL``, ``THREEM_EXTRACTOR_MODEL`` and
``THREEM_EXTRACTOR_API_KEY``. Extraction and alignment results are cached as JSON,
so an interrupted run resumes and failed groups are retried on the next run.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Optional

from .. import config

Chat = Callable[[list[dict], float, int], str]

EXTRACT_BATCH_SIZE = 3
EXTRACT_MAX_ATTEMPTS = 4
EXTRACT_MAX_TOKENS = 6000
ALIGN_MAX_TOKENS = 8192
ALIGN_MAX_ATTEMPTS = 6

EXTRACT_SYSTEM = (
    "You are a strict information extraction engine. "
    "Return ONLY valid JSON. Do not include any extra text."
)

ALIGN_SYSTEM = (
    "You are a semantic alignment assistant. "
    "Identify which text fragments from paraphrased summaries of the same "
    "news article refer to the same real-world concept.\n"
    "CRITICAL: Your response MUST be a single valid JSON object and nothing else. "
    "Do NOT include any explanation, commentary, markdown fences, or extra text. "
    "Output ONLY the raw JSON object, starting with '{' and ending with '}'."
)

TYPE_LABELS = {"E": "entity", "T": "time_number", "P": "proposition"}


# --------------------------------------------------------------------------- LLM endpoint
class ChatError(RuntimeError):
    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def default_chat() -> Chat:
    """Chat function for the endpoint configured through the THREEM_EXTRACTOR_* variables."""
    import requests

    base_url = os.environ.get("THREEM_EXTRACTOR_BASE_URL", "http://127.0.0.1:8011/v1").rstrip("/")
    model = os.environ.get("THREEM_EXTRACTOR_MODEL", "Ministral-3-14B")
    api_key = os.environ.get("THREEM_EXTRACTOR_API_KEY", "EMPTY")

    def chat(messages: list[dict], temperature: float, max_tokens: int) -> str:
        response = requests.post(
            f"{base_url}/chat/completions",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            json={"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens},
            timeout=300)
        if response.status_code != 200:
            raise ChatError(f"HTTP {response.status_code}: {response.text[:300]}", response.status_code)
        choices = response.json().get("choices") or []
        if not choices:
            raise ChatError("response has no choices")
        content = (choices[0].get("message") or {}).get("content")
        if isinstance(content, list):
            content = "".join(block.get("text", "") for block in content if isinstance(block, dict))
        if not isinstance(content, str) or not content.strip():
            raise ChatError(f"empty response content (finish_reason={choices[0].get('finish_reason')!r})")
        return content

    return chat


# --------------------------------------------------------------------------- units
def canon(text: str) -> str:
    return "".join((text or "").strip().split())


def unit_ent(entity: dict) -> str:
    return f"ENT::{entity.get('type', 'MISC')}::{canon(entity.get('text', ''))}"


def unit_tn(item: dict) -> str:
    return f"{item.get('kind', 'NUM')}::{canon(item.get('text', ''))}"


def unit_prop(prop: dict) -> str:
    polarity = "NEG" if prop.get("negated", False) else "POS"
    return (f"PROP::{canon(prop.get('predicate', ''))}::{canon(prop.get('arg0', ''))}"
            f"::{canon(prop.get('arg1', ''))}::{polarity}")


def build_units(parsed: dict) -> dict[str, set[str]]:
    entities = {unit_ent(e) for e in parsed.get("entities", []) if canon(e.get("text", ""))}
    time_numbers = {unit_tn(t) for t in parsed.get("time_numbers", []) if canon(t.get("text", ""))}
    propositions = {unit_prop(p) for p in parsed.get("propositions", []) if canon(p.get("predicate", ""))}
    return {"E": entities, "T": time_numbers, "P": propositions,
            "U": entities | time_numbers | propositions}


def decode_entity(unit: str) -> Optional[dict]:
    parts = unit.split("::", 2)
    if len(parts) != 3 or parts[0] != "ENT" or not parts[2]:
        return None
    return {"text": parts[2], "type": parts[1]}


def decode_tn(unit: str) -> Optional[dict]:
    parts = unit.split("::", 1)
    if len(parts) != 2 or parts[0] not in ("TIME", "NUM") or not parts[1]:
        return None
    return {"text": parts[1], "kind": parts[0]}


def decode_prop(unit: str) -> Optional[dict]:
    parts = unit.split("::", 4)
    if len(parts) != 5 or parts[0] != "PROP" or not parts[1]:
        return None
    _, predicate, arg0, arg1, polarity = parts
    return {"predicate": predicate, "arg0": arg0, "arg1": arg1, "negated": polarity == "NEG"}


def units_to_parsed(units: dict[str, set[str]]) -> dict:
    return {
        "entities": [x for x in (decode_entity(u) for u in units["E"]) if x],
        "time_numbers": [x for x in (decode_tn(u) for u in units["T"]) if x],
        "propositions": [x for x in (decode_prop(u) for u in units["P"]) if x],
    }


def empty_parsed() -> dict:
    return {"entities": [], "time_numbers": [], "propositions": []}


# --------------------------------------------------------------------------- extraction
def _first_json_object(text: str) -> str:
    start = text.find("{")
    if start == -1:
        raise ValueError("response contains no JSON object")
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start:index + 1]
    raise ValueError("response JSON braces are unbalanced")


def load_json_object(text: str) -> dict:
    """Parse the extractor's reply: strip ``<think>`` blocks and code fences, fall back to the first ``{...}``."""
    text = re.sub(r"<think>.*?</think>", "", (text or "").strip(), flags=re.S).strip()
    if not text:
        raise ValueError("response is empty")
    fence = re.match(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = json.loads(_first_json_object(text))
    if not isinstance(parsed, dict):
        raise ValueError("JSON root is not an object")
    return parsed


def validate_span_copy(parsed: dict, summary: str) -> dict:
    """Keep only values copied verbatim from the summary (or empty), within the per-type limits."""
    def ok(value: str) -> bool:
        return value == "" or value in summary

    out = empty_parsed()
    for entity in parsed.get("entities", [])[:10]:
        text = str(entity.get("text", ""))
        if ok(text):
            out["entities"].append({"text": text, "type": str(entity.get("type", "MISC"))})
    for item in parsed.get("time_numbers", [])[:10]:
        text = str(item.get("text", ""))
        if ok(text):
            out["time_numbers"].append({"text": text, "kind": str(item.get("kind", "NUM"))})
    for prop in parsed.get("propositions", [])[:8]:
        predicate, arg0, arg1 = (str(prop.get(k, "")) for k in ("predicate", "arg0", "arg1"))
        if all(ok(value) for value in (predicate, arg0, arg1)):
            out["propositions"].append({"predicate": predicate, "arg0": arg0, "arg1": arg1,
                                        "negated": bool(prop.get("negated", False))})
    return out


def build_extract_messages(items: list[dict]) -> list[dict]:
    """``items``: ``[{"id", "language", "summary"}]`` (at most a few summaries per request)."""
    payload = {"items": [{"id": str(it["id"]), "language": str(it["language"]), "summary": str(it["summary"])}
                         for it in items]}
    user = (
        "You will extract information for multiple summaries in one pass.\n"
        f"INPUT_JSON:\n{json.dumps(payload, ensure_ascii=False)}\n\n"
        "Return ONLY valid JSON with this exact root schema:\n"
        "{\n"
        '  "items": [\n'
        "    {\n"
        '      "id": "...",\n'
        '      "entities": [{"text": "...", "type": "PER|ORG|GPE|LOC|MISC"}],\n'
        '      "time_numbers": [{"text": "...", "kind": "TIME|NUM"}],\n'
        '      "propositions": [{"predicate": "...", "arg0": "...", "arg1": "...", "negated": true|false}]\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "1) Output MUST be valid JSON only.\n"
        "2) Keep one output object for each input id.\n"
        "3) Every extracted field value MUST be exact substring copied from that id's summary, or empty string \"\".\n"
        "4) Limits per id: entities<=10, time_numbers<=10, propositions<=8.\n"
        "5) If nothing found for a field, return an empty list.\n"
    )
    return [{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": user}]


def parse_extract_reply(raw: dict, summary_by_id: dict[str, str]) -> dict[str, Optional[dict]]:
    """``id -> parsed units``; ``None`` for an id the extractor did not return."""
    items = raw.get("items")
    if not isinstance(items, list):
        raise ValueError("reply is missing the `items` list")
    parsed: dict[str, Optional[dict]] = {}
    for obj in items:
        if not isinstance(obj, dict):
            continue
        rid = str(obj.get("id", "")).strip()
        if rid not in summary_by_id:
            continue
        candidate = obj.get("parsed") if isinstance(obj.get("parsed"), dict) else {
            "entities": obj.get("entities", []),
            "time_numbers": obj.get("time_numbers", []),
            "propositions": obj.get("propositions", []),
        }
        try:
            parsed[rid] = validate_span_copy(candidate, summary_by_id[rid])
        except Exception:
            parsed[rid] = None
    if not parsed:
        raise ValueError("no valid item id in reply")
    for rid in summary_by_id:
        parsed.setdefault(rid, None)
    return parsed


def extract_batch(items: list[dict], chat: Chat, temperature: float = 0.0,
                  backoff: float = 5.0) -> dict[str, Optional[dict]]:
    """Extract units for one request batch; up to four attempts, ``{}`` if all fail."""
    messages = build_extract_messages(items)
    summary_by_id = {str(it["id"]): str(it["summary"]) for it in items}
    for attempt in range(1, EXTRACT_MAX_ATTEMPTS + 1):
        try:
            return parse_extract_reply(load_json_object(chat(messages, temperature, EXTRACT_MAX_TOKENS)),
                                       summary_by_id)
        except Exception:
            if attempt < EXTRACT_MAX_ATTEMPTS:
                time.sleep(backoff * attempt)
    return {}


# --------------------------------------------------------------------------- alignment
_LIST_NUMBER = re.compile(r"^\s*(\d+)\s*[.)]\s*")


def build_align_prompt(units: list[str], label: str) -> str:
    units_str = "\n".join(f"  {i + 1}. {u}" for i, u in enumerate(units))
    return (
        f"The following are '{label}' units extracted from multiple summaries "
        f"of the same news article (same language).\n"
        f"Some units may refer to the same concept using different surface forms "
        f"(e.g. abbreviations, partial names, paraphrases).\n\n"
        f"Units:\n{units_str}\n\n"
        f"Instructions:\n"
        f"1. Group units that are semantically equivalent.\n"
        f"2. Choose the most complete/canonical surface form as the group representative.\n"
        f"3. Return ONLY a JSON object: each original unit string (key) -> "
        f"canonical unit string (value).\n"
        f"   Every unit must appear as a key. Non-equivalent units map to themselves.\n"
        f"4. Do NOT alter the structured prefix (e.g. 'ENT::PERSON::') — "
        f"only normalise the text portion at the end.\n\n"
        f"Output format rules (STRICTLY FOLLOW):\n"
        f"- Your entire response must be a single JSON object.\n"
        f"- Start your response with '{{' and end with '}}'.\n"
        f"- Do NOT wrap the JSON in markdown fences (no ```json or ```).\n"
        f"- Do NOT include any explanation, preamble, or text outside the JSON.\n"
        f"- All {len(units)} input units must appear as keys in the JSON.\n\n"
        f"Example output shape (do not copy values, use actual mappings):\n"
        f"{{\n"
        f'  "<original unit 1>": "<canonical unit>",\n'
        f'  "<original unit 2>": "<canonical unit>"\n'
        f"}}\n\n"
        f"Respond with the JSON object now:"
    )


def parse_json_mapping(raw: str) -> Optional[dict[str, str]]:
    raw = re.sub(r"^```[^\n]*\n?", "", raw.strip())
    raw = re.sub(r"\n?```$", "", raw.strip())
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return {str(k): str(v) for k, v in obj.items()}
    except json.JSONDecodeError:
        pass
    # First complete JSON object only: the model sometimes emits the same object twice.
    start = raw.find("{")
    if start >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(raw[start:])
            if isinstance(obj, dict):
                return {str(k): str(v) for k, v in obj.items()}
        except json.JSONDecodeError:
            pass
    return None


def resolve_mapping(raw: dict[str, str], sorted_units: list[str]) -> dict[str, str]:
    """Map the LLM's keys / values back onto the unit strings it was shown.

    The prompt lists units as ``"  1. PROP::..."`` and the model often answers with
    those list numbers, either bare (``"8": "10"``) or glued to the unit
    (``"1. PROP::...": "20. PROP::..."``). Real units never start with a digit, so a
    leading list number is stripped and a bare number is looked up in the list.
    A canonical value that cannot be decoded back into a unit (e.g. an entity
    without its ``ENT::<type>::`` prefix) maps the unit to itself instead of
    dropping it.
    """
    decoders = {"ENT": decode_entity, "PROP": decode_prop, "TIME": decode_tn, "NUM": decode_tn}
    unit_set = set(sorted_units)

    def by_index(number: str) -> Optional[str]:
        index = int(number)
        return sorted_units[index - 1] if 1 <= index <= len(sorted_units) else None

    def resolve(token: Any, is_key: bool) -> Optional[str]:
        token = str(token).strip()
        if token in unit_set:
            return token
        if token.isdigit():
            return by_index(token)
        match = _LIST_NUMBER.match(token)
        if match:
            rest = token[match.end():]
            if rest in unit_set or (rest and not is_key):
                return rest
            if not rest:
                return by_index(match.group(1))
            return None
        return token if not is_key else None

    out: dict[str, str] = {}
    for key, value in raw.items():
        resolved_key, resolved_value = resolve(key, True), resolve(value, False)
        if resolved_key is None or resolved_value is None:
            continue
        decode = decoders.get(resolved_key.split("::", 1)[0])
        if decode is not None and decode(resolved_key) is not None and decode(resolved_value) is None:
            resolved_value = resolved_key
        out[resolved_key] = resolved_value
    return out


def canonical_mapping(units: set[str], label: str, chat: Chat,
                      backoff: float = 5.0) -> tuple[dict[str, str], bool]:
    """``(unit -> canonical unit, ok)``; ``ok`` is False when the LLM call or its parsing failed."""
    if len(units) <= 1:
        return {u: u for u in units}, True
    sorted_units = sorted(units)
    messages = [{"role": "system", "content": ALIGN_SYSTEM},
                {"role": "user", "content": build_align_prompt(sorted_units, label)}]
    raw: Optional[str] = None
    for attempt in range(ALIGN_MAX_ATTEMPTS):
        try:
            raw = chat(messages, 0.0, ALIGN_MAX_TOKENS).strip()
            break
        except Exception as error:
            status = getattr(error, "status_code", None)
            if status is not None and status not in (408, 429, 500, 502, 503, 504):
                break
            time.sleep(min(90.0, backoff * (2 ** attempt)))
    mapping = parse_json_mapping(raw) if raw else None
    if mapping is None:
        return {u: u for u in units}, False
    mapping = resolve_mapping(mapping, sorted_units)
    for unit in units:
        mapping.setdefault(unit, unit)
    return mapping, True


def align_group(units_list: list[dict[str, set[str]]], chat: Chat,
                backoff: float = 5.0) -> tuple[list[dict[str, set[str]]], bool]:
    """Align the unit sets of one item's summaries. Returns ``(aligned, ok)``."""
    ok = True
    for typ, label in TYPE_LABELS.items():
        all_units: set[str] = set().union(*[d[typ] for d in units_list])
        if not all_units:
            continue
        mapping, call_ok = canonical_mapping(all_units, label, chat, backoff=backoff)
        ok = ok and call_ok
        for d in units_list:
            d[typ] = {mapping.get(u, u) for u in d[typ]}
    for d in units_list:
        d["U"] = d["E"] | d["T"] | d["P"]
    return units_list, ok


# --------------------------------------------------------------------------- scoring
def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity; NaN if both sets are empty."""
    union = a | b
    if not union:
        return float("nan")
    return len(a & b) / len(union)


def pairwise_jaccard(unit_sets: list[set[str]]) -> float:
    """Mean Jaccard over all pairs; pairs of two empty sets are excluded. NaN if no valid pair."""
    scores = [j for j in (jaccard(a, b) for a, b in combinations(unit_sets, 2)) if not math.isnan(j)]
    if not scores:
        return float("nan")
    return sum(scores) / len(scores)


def item_scores(parsed_list: list[dict]) -> dict[str, float]:
    """C^sum_i of one item from the aligned units of its summaries, overall and per unit type."""
    units = [build_units(parsed) for parsed in parsed_list]
    return {
        "csum": pairwise_jaccard([u["U"] for u in units]),
        "csum_entity": pairwise_jaccard([u["E"] for u in units]),
        "csum_time_number": pairwise_jaccard([u["T"] for u in units]),
        "csum_proposition": pairwise_jaccard([u["P"] for u in units]),
    }


# --------------------------------------------------------------------------- pipeline
# Extraction passes of the paper's run: the temperature-0 run, two temperature-0
# re-runs over the summaries still missing, then one pass at temperature 0.1.
PAPER_EXTRACT_TEMPERATURES: tuple[float, ...] = (0.0, 0.0, 0.0, 0.1)

def _read_json(path: Path) -> Optional[dict]:
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _safe(component: Any) -> str:
    return str(component).strip().replace("/", "_") or "_"


def compute(records: list[dict], dataset: str, lang: str, cache_dir: Path,
            chat: Optional[Chat] = None, group_size: Optional[int] = None,
            extract_temperatures: tuple[float, ...] = PAPER_EXTRACT_TEMPERATURES,
            backoff: float = 5.0) -> dict:
    """Run extraction, alignment and scoring for one model x dataset x language.

    ``records`` are the inference records (``id``, ``realisation``, ``summary``).
    Only items with exactly ``group_size`` summaries, all extracted and aligned, are
    scored; the others are counted in ``n_items_skipped``.

    ``extract_temperatures`` lists the extraction passes: every summary whose
    extraction is still missing after one pass is requested again in the next, at
    that pass's temperature. The default is the schedule of the paper's run.
    """
    group_size = group_size or config.GROUP_SIZE[dataset]
    language_name = config.LANGUAGE_NAMES[lang]
    groups: dict[str, list[dict]] = {}
    for index, record in enumerate(records):
        groups.setdefault(str(record["id"]), []).append({**record, "_uid": str(index)})

    per_item: dict[str, dict[str, float]] = {}
    skipped = 0
    for item_id, members in groups.items():
        extract_dir = cache_dir / "extracted" / _safe(item_id)
        aligned_dir = cache_dir / "aligned" / _safe(item_id)
        paths = {m["_uid"]: f"{_safe(m['realisation'])}.json" for m in members}

        # 1) extraction (cached per summary; failures are not written, so they are retried)
        for temperature in extract_temperatures:
            pending = [m for m in members if not (extract_dir / paths[m["_uid"]]).exists()]
            if not pending:
                break
            chat = chat or default_chat()
            for start in range(0, len(pending), EXTRACT_BATCH_SIZE):
                batch = pending[start:start + EXTRACT_BATCH_SIZE]
                parsed = extract_batch(
                    [{"id": m["_uid"], "language": language_name, "summary": str(m["summary"])} for m in batch],
                    chat, temperature=temperature, backoff=backoff)
                for m in batch:
                    if parsed.get(m["_uid"]) is not None:
                        _write_json(extract_dir / paths[m["_uid"]],
                                    {"id": item_id, "realisation": m["realisation"],
                                     "summary": m["summary"], "parsed": parsed[m["_uid"]],
                                     "extract_temperature": temperature})
        extracted = [_read_json(extract_dir / paths[m["_uid"]]) for m in members]
        if len(members) != group_size or any(e is None for e in extracted):
            skipped += 1
            continue

        # 2) alignment (cached per item; written only when every LLM call succeeded)
        aligned = [_read_json(aligned_dir / paths[m["_uid"]]) for m in members]
        if any(a is None for a in aligned):
            chat = chat or default_chat()
            units_list, ok = align_group([build_units(e["parsed"]) for e in extracted], chat, backoff=backoff)
            if not ok:
                skipped += 1
                continue
            aligned = []
            for m, e, units in zip(members, extracted, units_list):
                payload = {**e, "parsed": units_to_parsed(units), "aligned": True}
                _write_json(aligned_dir / paths[m["_uid"]], payload)
                aligned.append(payload)

        # 3) scoring
        per_item[item_id] = item_scores([a["parsed"] for a in aligned])

    return {"per_item": per_item, "n_items": len(per_item), "n_items_skipped": skipped,
            **{key: 100.0 * _nanmean([scores[key] for scores in per_item.values()])
               for key in ("csum", "csum_entity", "csum_time_number", "csum_proposition")}}


def _nanmean(values: list[float]) -> float:
    kept = [v for v in values if not math.isnan(v)]
    return sum(kept) / len(kept) if kept else float("nan")
