"""Bounded deterministic proofs with V5 model fallback."""

import re

from datetime import date
from decimal import Decimal
from math import isfinite
from time import perf_counter

from evaluation import advanced_factual_judge_v5 as v5

from evaluation.advanced_factual_judge import (
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT,
    validate_judge_input,
    validate_judgement,
)


PROMPT_VERSION = "factual-judge-v6"

build_judge_prompt = v5.build_judge_prompt


NUMBER = r"[0-9]{1,9}(?:\.[0-9]{1,6})?"

UNIT = (
    r"(?:milliseconds|seconds|percent|bytes|"
    r"megabytes|gigabytes|requests|jobs|connections)"
)

NOUN = (
    r"[a-z][a-z0-9_-]*"
    r"(?: [a-z][a-z0-9_-]*){0,7}"
)

BAD = re.compile(
    r"\b(?:not|no|never|may|might|could|would|"
    r"possible|estimated|approximately|if|or|and|"
    r"previous|historical|former|planned|"
    r"reported|alleged)\b"
)


OPERATORS = {
    "exceeded": lambda a, b: a > b,
    "was greater than": lambda a, b: a > b,
    "was at least": lambda a, b: a >= b,
    "was below": lambda a, b: a < b,
    "was less than": lambda a, b: a < b,
    "was at most": lambda a, b: a <= b,
}


COMPARISON = re.compile(
    rf"the (?:observed|measured|recorded) "
    rf"(?P<metric>{NOUN}) "
    rf"(?P<op>{'|'.join(OPERATORS)}) "
    rf"(?P<amount>{NUMBER}) (?P<unit>{UNIT})\."
)


MEASUREMENT = re.compile(
    rf"the (?:observed|measured|recorded) "
    rf"(?P<metric>{NOUN})"
    rf"(?: for the specified "
    rf"(?P<scope>request|transaction|operation|connection))?"
    rf" was (?P<amount>{NUMBER}) (?P<unit>{UNIT})\."
)


INTERVAL_CLAIM = re.compile(
    rf"the (?P<event>{NOUN}) ran while "
    rf"the (?P<window>{NOUN}) was active\."
)


INTERVAL_EVIDENCE = re.compile(
    rf"the (?P<subject>{NOUN}) ran from "
    rf"(?P<start>[0-9]{{2}}:[0-9]{{2}})"
    rf" until (?P<end>[0-9]{{2}}:[0-9]{{2}}) utc on "
    rf"(?P<day>the specified date|that same date|"
    rf"[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}})\."
)


ACTOR = (
    r"(?:[a-z0-9_-]+ ){0,3}"
    r"(?:worker|service|server|application|database|node)"
    r"(?: [a-z0-9_-]+)?"
)

ACTION = (
    r"(?:stopped|started) "
    r"(?:processing jobs|accepting requests|serving requests)"
)

PROPERTY = (
    r"(?:pending (?:job )?queue|error rate|"
    r"request latency|connection count|"
    r"memory utilization|cpu utilization)"
)

CHANGE = (
    r"(?:increased|decreased|remained unchanged)"
)

SCOPE = r"(?: during incident [a-z0-9_-]+)?"


COMPOUND = re.compile(
    rf"(?P<first>(?:the )?(?P<actor>{ACTOR}) {ACTION}) "
    rf"and its (?P<property>{PROPERTY}) "
    rf"(?P<change>{CHANGE})\."
)


OBSERVATION = re.compile(
    rf"(?P<first>(?:the )?{ACTOR} {ACTION})"
    rf"(?P<scope>{SCOPE})\."
)


PROPERTY_FACT = re.compile(
    rf"the (?P<property>{PROPERTY}) "
    rf"(?:for|belonging to|of) "
    rf"(?:the )?(?P<same>same )?"
    rf"(?P<actor>{ACTOR}) "
    rf"(?P<change>{CHANGE})(?P<scope>{SCOPE})\."
)


def normalize(text):
    return " ".join(
        text.casefold().split()
    )


def proof(verdict, rule, ids, reason):
    return {
        "verdict": verdict,
        "evidence_ids": ids,
        "reason": reason,
        "proof_rule": rule,
    }


def numeric_proof(claim, evidence):
    """Compare explicitly measured values in matching units."""

    if len(evidence) != 1:
        return None

    c = COMPARISON.fullmatch(claim)
    e = MEASUREMENT.fullmatch(evidence[0])

    if not c or not e:
        return None

    metric = c["metric"]

    suffix = re.fullmatch(
        rf"(?P<base>{NOUN}) for the specified "
        rf"(?P<scope>request|transaction|operation|connection)",
        e["metric"],
    )

    scope = e["scope"]
    evidence_metric = e["metric"]

    if suffix:
        if scope:
            return None

        scope = suffix["scope"]
        evidence_metric = suffix["base"]

    if (
        metric != evidence_metric
        or c["unit"] != e["unit"]
        or BAD.search(metric)
        or (
            scope
            and not metric.startswith(scope + " ")
        )
    ):
        return None

    actual = Decimal(e["amount"])
    threshold = Decimal(c["amount"])

    matched = OPERATORS[c["op"]](
        actual, threshold
    )

    return proof(
        "supported" if matched else "contradicted",
        "numeric_threshold",
        ["1"],
        (
            f"Recorded {metric}: "
            f"{actual} {c['unit']}. "
            f"Comparison against "
            f"{threshold} {c['unit']}: {matched}."
        ),
    )


def minute(value):
    hours, minutes = map(int, value.split(":"))

    if hours >= 24 or minutes >= 60:
        return None

    return hours * 60 + minutes


def same_day(first, second):

    if (
        first == "the specified date"
        and second == "that same date"
    ):
        return True

    try:
        return (
            date.fromisoformat(first)
            == date.fromisoformat(second)
        )

    except ValueError:
        return False


def interval_proof(claim, evidence):
    """Resolve unambiguous same-date UTC time relationships."""

    if len(evidence) != 2:
        return None

    c = INTERVAL_CLAIM.fullmatch(claim)

    items = [
        INTERVAL_EVIDENCE.fullmatch(item)
        for item in evidence
    ]

    if not c or not all(items):
        return None

    if (
        c["event"] == c["window"]
        or BAD.search(c["event"])
        or BAD.search(c["window"])
    ):
        return None

    if not same_day(
        items[0]["day"],
        items[1]["day"],
    ):
        return None

    times = {}

    for index, item in enumerate(items, 1):

        start = minute(item["start"])
        end = minute(item["end"])

        if (
            start is None
            or end is None
            or start >= end
            or item["subject"] in times
        ):
            return None

        times[item["subject"]] = (
            start,
            end,
            str(index),
        )

    if set(times) != {
        c["event"],
        c["window"],
    }:
        return None

    a, b, event_id = times[c["event"]]
    x, y, window_id = times[c["window"]]

    if b < x or y < a:

        verdict = "contradicted"

        reason = (
            "Recorded UTC intervals are disjoint "
            "on the same date."
        )

    elif x < a and b < y:

        verdict = "supported"

        reason = (
            "The recorded event interval is strictly "
            "contained within the active interval."
        )

    else:
        # Do not guess boundary or partial-overlap semantics.
        return None

    return proof(
        verdict,
        "utc_interval",
        sorted([event_id, window_id]),
        reason,
    )


def canonical_actor(text):
    return text.removeprefix("the ")


def compound_proof(claim, evidence):
    """Verify compound observations with explicit entity scope."""

    if len(evidence) != 2:
        return None

    c = COMPOUND.fullmatch(claim)

    if not c:
        return None

    actor = canonical_actor(c["actor"])

    if BAD.search(actor):
        return None

    for i, j in ((0, 1), (1, 0)):

        a = OBSERVATION.fullmatch(evidence[i])
        b = PROPERTY_FACT.fullmatch(evidence[j])

        if not a or not b:
            continue

        if (
            canonical_actor(a["first"])
            != canonical_actor(c["first"])
            or a["scope"] != b["scope"]
            or b["property"] != c["property"]
            or b["change"] != c["change"]
            or BAD.search(b["actor"])
        ):
            continue

        same = actor == b["actor"]

        if b["same"] and not same:
            continue

        if same and not b["same"]:
            # Matching descriptions alone may be ambiguous.
            continue

        if same:

            verdict = "supported"

            reason = (
                "Both observations explicitly identify "
                "the same entity and matching incident scope."
            )

        else:

            verdict = "unsupported"

            reason = (
                "The first observation is established. "
                "The property observation does not identify "
                "the claimed entity, so the second part "
                "of the claim is not established."
            )

        return proof(
            verdict,
            "scoped_compound",
            sorted([str(i + 1), str(j + 1)]),
            reason,
        )

    return None


def resolve_new_proof(claim, evidence):

    claim, evidence = validate_judge_input(
        claim, evidence
    )

    claim = normalize(claim)

    evidence = [
        normalize(item)
        for item in evidence
    ]

    for rule in (
        numeric_proof,
        interval_proof,
        compound_proof,
    ):

        result = rule(claim, evidence)

        if result is not None:
            return result

    return None


def resolve_deterministically(claim, evidence):

    original = v5.resolve_deterministically(
        claim, evidence
    )

    if original is not None:
        return original

    return resolve_new_proof(claim, evidence)


def evaluate_factual_claim(
    claim,
    evidence,
    model=DEFAULT_MODEL,
    timeout=DEFAULT_TIMEOUT,
):

    started = perf_counter()

    claim, evidence = validate_judge_input(
        claim, evidence
    )

    if (
        not isinstance(model, str)
        or not model.strip()
        or len(model) > 200
    ):
        raise ValueError("Invalid model name.")

    if (
        type(timeout) not in (int, float)
        or not isfinite(timeout)
        or not 0 < timeout <= 300
    ):
        raise ValueError("Invalid request timeout.")

    result = resolve_deterministically(
        claim, evidence
    )

    if result is None:

        return v5.evaluate_factual_claim(
            claim,
            evidence,
            model=model,
            timeout=timeout,
        )

    validated = validate_judgement(
        {
            key: result[key]
            for key in (
                "verdict",
                "evidence_ids",
                "reason",
            )
        },
        len(evidence),
    )

    return {
        **validated,
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "evidence_count": len(evidence),
        "attempts": 0,
        "execution_path": "deterministic",
        "proof_rule": result["proof_rule"],
        "component_count": 0,
        "component_relationships": [],
        "latency_seconds": round(
            perf_counter() - started,
            6,
        ),
    }
