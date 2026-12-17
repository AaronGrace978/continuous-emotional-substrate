"""Local sequence chat. Only numeric observations reach the algebra engine."""

import json
import re

from sequence_lab import decimal, experiment, parse_series


_KEY = "verified_sequences_v1"
_MAX_CHECKS = 16
_BY_ID = re.compile(r"recall (?:sequence|check) #(\d{1,12})[.!?]*", re.I)
_NEXT = re.compile(r"test next\s*:\s*(.*)", re.I)
_LABEL = re.compile(r"\b(?:(?:phenomenon|series|sequence)\s+)?([AB])\s*(?:\(n\))?\s*[:=]\s*", re.I)
_SINGLE = re.compile(r"\b(?:sequence|series)\s*[:=]\s*", re.I)
_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
_LIST = re.compile(rf"{_NUMBER}(?:(?:[ \t]*,[ \t\n]*|[ \t]+){_NUMBER})*")
_RECALL = re.compile(
    r"(?:please\s+)?(recall|recheck|revisit|verify|show|retrieve|check again)"
    r"\s+(?:(?:the|my|our|these|those|both|last|previous|saved|verified|two)\s+)*"
    r"(?:sequences?|series|sequence (?:comparison|result|analysis)|phenomena|pair|"
    r"(?:sequences? |phenomena )?a (?:and|&) b)(?: again)?[.!?]*", re.I)
_HINT = ("Use A: 1, 2, 5, 10, 17, 26 and B: 4, 7, 16, 31, 52, 79. "
         "Enter 5–64 observations per series, separated by spaces or commas.")


def _read_list(raw):
    raw = raw.strip()
    closing = {"[": "]", "(": ")"}.get(raw[:1])
    if closing:
        raw = raw[1:].lstrip()
    # Do not ingest the 1 in an inline "1. Identify..." after a list.
    if not closing:
        questions = re.search(r"\s+1[.)]\s+(?=(?:identify|find|calculate|what|construct|predict|explain|analyze)\b)", raw, re.I)
        if questions and len(re.findall(_NUMBER, raw[:questions.start()])) >= 5:
            raw = raw[:questions.start()]
    match = _LIST.match(raw)
    if not match:
        raise ValueError(_HINT)
    tail = raw[match.end():]
    if closing:
        tail = tail.lstrip()
        if not tail.startswith(closing):
            raise ValueError(_HINT)
        tail = tail[1:]
    # A trailing period or the first numbered question is not an observation.
    if re.match(r"\s+(?:(?:nan|inf(?:inity)?)\b|and\s+[+\-\d.])", tail, re.I):
        raise ValueError(_HINT)
    if tail and not re.match(r"^(?:[.;?!](?:\s|$)|\s+(?:[A-Za-z]|[0-9]+[.)]\s)|\s*$)", tail):
        raise ValueError(_HINT)
    return match.group()


def extract(message):
    """Recognize explicitly labelled series without grabbing unrelated prose numbers."""
    text = message.replace("−", "-").replace("**", "").replace("`", "")
    labels = list(_LABEL.finditer(text))
    if not labels:
        single = _SINGLE.search(text)
        if single and re.match(r"[\[(+\d.\-]", text[single.end():]):
            return [_read_list(text[single.end():])]
        return None
    if not any(re.match(r"[\[(+\d.\-]", text[m.end():]) for m in labels):
        return None
    if not any(re.match(r"(?:sequence|series|phenomenon)", m[0], re.I) for m in labels):
        # Don't intercept ordinary scalar assignments, grades or multiple-choice answers.
        def count(m):
            chunk = text[m.end():].lstrip("[(").lstrip()
            numbers = _LIST.match(chunk)
            return len(re.findall(_NUMBER, numbers[0])) if numbers else 0
        if max(map(count, labels)) < (5 if len(labels) == 1 else 3):
            return None
    if len(labels) > 2 or [m[1].upper() for m in labels] != list("AB"[:len(labels)]):
        raise ValueError(_HINT)
    if len(labels) == 1:
        return [_read_list(text[labels[0].end():])]
    first = text[labels[0].end():labels[1].start()].rstrip()
    first = re.sub(r"(?:,?\s+and|,)$", "", first, flags=re.I)
    return [_read_list(first), _read_list(text[labels[1].end():])]


def _signed(x):
    return (" + " if x >= 0 else " − ") + decimal(abs(x))


def _relationship(a, b, trials):
    if len(a) != len(b):
        return ["The series have different lengths. I need aligned observations to test a mapping."]
    lines = []
    # Identify the mapping on the training prefix. Never use the holdout to choose it.
    pivot = next((i for i in range(1, len(a) - 1) if a[i] != a[0]), None)
    if pivot is None:
        if len(set(b)) == 1:
            lines.append("Both series are constant. No unique affine map can be inferred.")
        else:
            lines.append("A is constant while B varies. No function of A alone reproduces B.")
    else:
        scale = (b[pivot] - b[0]) / (a[pivot] - a[0])
        shift = b[0] - scale * a[0]
        mismatch = next((i for i, (x, y) in enumerate(zip(a, b)) if scale*x + shift != y), None)
        if mismatch is None:
            factor = "" if scale == 1 else "−" if scale == -1 else decimal(scale)
            formula = (factor + "A" + (_signed(shift) if shift else "")) if scale else decimal(shift)
            lines.append(f"Mapping: B = {formula} matches all {len(a)} pairs.")
            if scale:
                lines.append("Invariant: ratios of differences are unchanged wherever defined. "
                             + ("The order is preserved." if scale > 0 else "The order is reversed."))
        else:
            lines.append(f"No single B = mA + b fits. The first distinct pair of A values "
                         f"fixes a map that fails at n = {mismatch}.")
    lines.append("Continuum: C(n, λ) = (1 − λ)A(n) + λB(n), 0 ≤ λ ≤ 1. "
                 "At λ = 0 this is A and at λ = 1 it is B.")
    if all(t["family"] != "geometric" for t in trials):
        lines.extend(_polynomial_path(a, b))
    return lines


def _polynomial_path(a, b):
    """Use only exact numeric coefficients, never user expressions, in SymPy."""
    try:
        import sympy as sp
    except ImportError:
        return []  # Fraction verification and the general interpolation still work.
    n, weight = sp.symbols("n λ")
    polynomials = []
    for values in (a, b):
        # Build a second fit independently of the finite-difference implementation.
        poly = sp.interpolate([(i, sp.Rational(v)) for i, v in enumerate(values[:3])], n)
        if any(poly.subs(n, i) != sp.Rational(v) for i, v in enumerate(values)):
            raise ValueError("Independent symbolic verification failed. No result was saved.")
        polynomials.append(poly)
    path = sp.collect(sp.expand((1-weight)*polynomials[0] + weight*polynomials[1]), n)
    if any(sp.expand(path.subs(weight, i) - p) != 0 for i, p in enumerate(polynomials)):
        raise ValueError("The symbolic path failed its endpoint checks.")
    pretty = str(path).replace("**2", "²").replace("*", "·")
    return [f"Symbolic check: C(n, λ) = {pretty}. Both endpoints verified."]


def analyze(inputs):
    series = [parse_series(text) for text in inputs]
    trials = [experiment(text) for text in inputs]
    lines = ["Local sequence check · indexing starts at n = 0"]
    if (len(series) == 2 and all(t["passed"] for t in trials)
            and trials[0]["family"] == trials[1]["family"]):
        lines.append(f"Both sequences follow a {trials[0]['family']} rule on the supplied points.")
    for name, values, trial in zip("AB", series, trials):
        if not trial["family"]:
            lines.append(f"{name}: no exact constant, linear, quadratic or geometric rule "
                         "fits the training points.")
            continue
        if not trial["passed"]:
            lines.append(f"{name}: {trial['formula']} failed at n = {len(values)-1}. "
                         f"Predicted {trial['expected']}, observed {trial['actual']}.")
            continue
        lines.append(f"{name}(n) = {trial['formula']} ({trial['family']}). "
                     f"Matched all {len(values)} observations, including the held-out {trial['actual']}.")
        if trial["family"] == "quadratic":
            diff = [y-x for x, y in zip(values, values[1:])]
            steps = ", ".join(map(decimal, diff[:6])) + (", …" if len(diff) > 6 else "")
            second = diff[1] - diff[0]
            increment = decimal(second) + "n" + (_signed(diff[0]) if diff[0] else "")
            lines.append(f"First differences of {name}: {steps}. "
                         f"The constant second difference is {decimal(second)}. "
                         f"Add the increment to the previous value: "
                         f"{name}(n + 1) = {name}(n) + ({increment}).")
    if not all(t["passed"] for t in trials):
        lines.append("Forecast withheld. Check the observations or try a different rule family.")
        return "\n\n".join(lines), False
    if len(series) == 2:
        lines.extend(_relationship(*series, trials))
    lines.append("Forecast under these rules\n" + "\n".join(
        f"{name} from n = {len(values)}: " + ", ".join(t["forecast"])
        for name, values, t in zip("AB", series, trials)))
    lines.append("Test: record the next observation independently. A mismatch rejects that exact rule. "
                 "Finite data cannot establish a unique continuation or a shared cause.")
    return "\n\n".join(lines), True


def _recent_inputs(history):
    # Prior, potentially incorrect assistant answers are never evidence.
    for turn in reversed(history):
        if turn.get("role") == "user":
            inputs = extract(turn.get("content", ""))
            if inputs:
                return inputs
    return None


def _extend(inputs, observations):
    if re.search(r",\s*,|^\s*,|,\s*$", observations):
        raise ValueError("Supply one new number per series, in the original order.")
    values = observations.replace("−", "-").replace(",", " ").split()
    if len(values) != len(inputs) or any(not re.fullmatch(_NUMBER, x) for x in values):
        raise ValueError("Supply one new number per series, in the original order.")
    # A new holdout is tested against the entire previously verified prefix.
    return [text + " " + x for text, x in zip(inputs, values)]


def sequence_reply(message, store=None, history=()):
    """Replay numeric evidence on recall. Leave non-sequence chat to the voice."""
    message = message.strip()
    recall = _RECALL.fullmatch(message)
    by_id = _BY_ID.fullmatch(message)
    followup = _NEXT.fullmatch(message)
    listing = message.lower() == "list sequence checks"
    try:
        inputs = None if recall or by_id or followup or listing else extract(message)
        if not (inputs or recall or by_id or followup or listing):
            return None
        records = json.loads(store.get_meta(_KEY, "[]")) if store is not None else []
        if listing:
            summaries = [f"#{r['id']} · {r['summary']}" for r in reversed(records)]
            return "\n".join(summaries) or "No verified sequence checks saved yet."
        if recall and recall[1].lower() in ("recheck", "revisit", "verify", "check again"):
            inputs = _recent_inputs(history)
        if not inputs:
            if by_id:
                match = next((r for r in records if r["id"] == int(by_id[1])), None)
                if match is None:
                    return "No saved check with that number. Try “List sequence checks”."
            elif records:
                match = records[-1]
            else:
                return "I have no saved sequence check yet. " + _HINT
            inputs = match["inputs"]
            if followup:
                inputs = _extend(inputs, followup[1])
        answer, passed = analyze(inputs)
    except ValueError as exc:
        return f"Local sequence check · {exc}"
    if passed and store is not None:
        # Retain evidence separately from biographical facts and the word tracker.
        canonical = [" ".join(text.replace(",", " ").split()) for text in inputs]
        saved = next((r for r in records if r["inputs"] == canonical), None)
        if saved is None:
            number = records[-1]["id"] + 1 if records else 1
            summary = " · ".join(f"{name} [{len(text.split())}] {text[:48]}"
                                 for name, text in zip("AB", canonical))
            saved = dict(id=number, inputs=canonical, summary=summary, report=answer)
            records.append(saved)
            store.set_meta(_KEY, json.dumps(records[-_MAX_CHECKS:]))
        answer += f"\n\nLocal check #{saved['id']} · Ask “Recall sequence #{saved['id']}” to rerun it."
    return answer
