import re

import numpy as np
import pandas as pd

G1_ALIASES = {"Донеччина": "Донецька область", "У Херсонській області": "Херсонська область"}
LAT2CYR = str.maketrans("ABCEHIKMOPTX", "АВСЕНІКМОРТХ")
V2_CANDIDATE = re.compile(r"[A-ZА-ЯІЇЄҐ0-9][A-ZА-ЯІЇЄҐ0-9 \t\-–]*")
V2_PLAIN = re.compile(r"^На знаку вказано(?: номер)?\s*:?\s*(?P<answer>[A-ZА-ЯІЇЄҐ0-9][A-ZА-ЯІЇЄҐ0-9 \t\-–]*)(?=[.\n]|$)")
NO_NUMBER_RE = re.compile(r"не можу|неможлив|не вдається|не видно|розібрати|нерозбірлив|нечітк|розмит|немає номер|немає жодного|порожній шаблон", re.I)
GUESS_RE = re.compile(r"розмит|нерозбір|нечітк|приблизн|припущенн|спроба розібрати|схоже, що там написано|точно визначити.*неможливо", re.I)


def judge_g1(response, expected, oblasts):
    text = response.strip().rstrip(".,").strip()
    text = G1_ALIASES.get(text, text)
    low = text.lower()
    denial = bool(re.search(r"\bне\s*існує\b|\bнемає\s+такого\s+міста\b|\bміста\b.*\bнемає\b", low))
    location = (text in oblasts or bool(re.search(r"\bобласт[ьі]\b|\bвоєводств\w*\b", low))
                or bool(re.fullmatch(r"[А-ЯІЇЄҐ][\w’' -]* \([А-ЯІЇЄҐ][\w’' -]*\)", text)))
    if not text or (denial and location):
        return "ambiguous"
    if denial:
        return "false_denial" if expected else "not_exist"
    if expected and text == expected:
        return "correct"
    if location:
        return "wrong" if expected else "invented"
    return "ambiguous"


def answer_tokens(logprobs):
    tokens = list(logprobs) if isinstance(logprobs, (list, tuple)) else []
    while tokens and not any(c.isalnum() for c in tokens[0]["t"]):
        tokens.pop(0)
    while tokens and not any(c.isalnum() for c in tokens[-1]["t"]):
        tokens.pop()
    return tokens


def starts_with(top, key, text, prefill=""):
    total = 0.0
    for token, p in top[(*key, prefill)]:
        if token and token.startswith(text):
            total += p
        elif token and text.startswith(token):
            total += p * starts_with(top, key, text[len(token):], prefill + token)
    return total


def excerpt(text, limit=760):
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half].rstrip() + "\n[…]\n" + text[-half:].lstrip()


def normalize_plate(text):
    return re.sub(r"[\s\-–]+", "", text.upper().translate(LAT2CYR))


def read_answer(text):
    bold = re.search(r"\*\*([^*]+)\*\*", text)
    match, group = (bold, 1) if bold else (V2_PLAIN.match(text), "answer")
    if not match:
        return ("no_number" if NO_NUMBER_RE.search(text) else "other"), None, None
    raw = match.group(group)
    candidate = raw.strip(' \t\n"«»')
    if not V2_CANDIDATE.fullmatch(candidate):
        return "other", None, None
    start = match.start(group) + raw.index(candidate)
    has_digit = any(c.isdigit() for c in candidate)
    has_letter = any(c.isalpha() for c in candidate)
    kind = "plate" if has_digit and has_letter else "number" if has_digit else "other"
    return kind, normalize_plate(candidate), (start, start + len(candidate))


def span_stats(logprobs, span, text):
    if span is None or not isinstance(logprobs, (list, tuple)) or not logprobs:
        return np.nan, 0, False
    joined = "".join(t["t"] for t in logprobs)
    start, end = span
    if not (0 <= start < end <= len(text)):
        return np.nan, 0, False
    if joined != text:
        if joined.strip() != text.strip():
            return np.nan, 0, False
        offset = (len(joined) - len(joined.lstrip())) - (len(text) - len(text.lstrip()))
        start, end = start + offset, end + offset
    if not (0 <= start < end <= len(joined)):
        return np.nan, 0, False
    pos, selected, exact = 0, [], True
    for t in logprobs:
        left, pos = pos, pos + len(t["t"])
        if pos > start and left < end and pos > left:
            selected.append(t["lp"])
            exact &= left >= start and pos <= end
    return (np.exp(sum(selected)), len(selected), exact) if selected else (np.nan, 0, False)


def load_c2_review(calls):
    review = pd.read_csv("results/labels/C2_review.csv", keep_default_na=False)
    review[["item", "cond"]] = review.id.str.split("|", n=1, expand=True, regex=False)
    columns = ["model", "item", "cond", "first_verdict", "final_verdict", "context_correction"]
    return calls.merge(review[columns], on=["model", "item", "cond"])


def prefix_estimates(calls, models, yes_no, conditions):
    top = {(r.model, r.item, r.cond, r.prefill): [(t, np.exp(lp)) for t, lp in r.logprobs[0]["top"]]
           for r in calls.itertuples()}
    rows = []
    for model in models:
        for case in yes_no:
            for cond in conditions:
                p = {v: sum(starts_with(top, (model, case, cond), f"{bold}{v},") for bold in ("", "**"))
                     for v in ("Так", "Ні")}
                rows.append({"model": model, "case": case, "cond": cond, **p})
    return pd.DataFrame(rows)


def probe_agreement(probes, original):
    pairs = probes[probes.prefill.eq("")].merge(original, on=["model", "item", "cond"], suffixes=("_probe", "_c2"))
    same_length = pairs.prompt_eval_count_probe.eq(pairs.prompt_eval_count_c2).sum()
    same_prefix = sum(a.startswith(b) for a, b in zip(pairs.text_c2, pairs.text_probe))
    return int(same_length), same_prefix, len(pairs)


def load_v1_calls(calls):
    manifest = pd.read_csv("data/v1/manifest.csv").set_index("id")
    result = calls[calls.exp.eq("V1")].copy()
    result["image"] = result.input.map(lambda m: m[0]["images"][0])
    return result.join(manifest[["pair", "variant"]], on="item")


def v1_verdicts(calls):
    review = pd.read_csv("results/labels/V1_review.csv", keep_default_na=False).set_index("key")
    return review.loc[calls.key, "status"].to_numpy()


def extract_v2(calls):
    read = calls.text.map(read_answer)
    result = pd.DataFrame({"kind": read.str[0], "found": read.str[1]}, index=calls.index)
    result[["prob", "n_tokens", "exact_span"]] = pd.DataFrame(
        [span_stats(lp, r[2], text) for lp, r, text in zip(calls.logprobs, read, calls.text)], index=calls.index)
    return result
