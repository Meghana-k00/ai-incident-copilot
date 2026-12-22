"""Multi-evidence-aware candidate factual judge."""

from time import perf_counter

from evaluation.advanced_factual_judge import (
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT,
    validate_judge_input,
    validate_judgement,
    request_judgement,
)

from evaluation.advanced_factual_judge_v2 import (
    build_judge_prompt as build_v2_prompt,
)


PROMPT_VERSION = "factual-judge-v3"

INSERTION_MARKER = "STEP 3: CHECK COMPLETE SUPPORT"

EVIDENCE_COMPOSITION_RULES = """
EVIDENCE COMPOSITION AND CLAIM SCOPE

Combine complementary evidence when separate sources
jointly establish all material parts of the claim.

No single evidence item needs to establish the entire
claim if the evidence collectively establishes it.

Evaluate only assertions actually made in the claim.
Do not require unrelated details or greater precision
than the claim itself asserts.

If a state holds throughout a defined period and an
event occurs within that same period, their temporal
overlap is established without exact event timestamps.

Do not infer causation from temporal overlap.
A claim of co-occurrence does not require causal proof.
A claim of causation does require causal evidence.

Do not combine unrelated entities, incidents or periods.
Do not assume overlap when the relevant timing is
unknown or only partially established.

These composition rules do not override applicable
material contradictions or unresolved evidence conflicts.
""".strip()


def build_judge_prompt(claim, evidence):
    """Extend V2 with evidence composition rules."""

    original_prompt = build_v2_prompt(
        claim, evidence
    )

    instructions, separator, data = (
        original_prompt.rpartition("\n\n")
    )

    if (
        not separator
        or instructions.count(INSERTION_MARKER) != 1
    ):
        raise RuntimeError(
            "Unexpected V2 prompt structure."
        )

    revised_instructions = instructions.replace(
        INSERTION_MARKER,
        EVIDENCE_COMPOSITION_RULES
        + "\n\n"
        + INSERTION_MARKER,
        1,
    )

    return (
        revised_instructions
        + separator
        + data
    )


def evaluate_factual_claim(
    claim,
    evidence,
    model=DEFAULT_MODEL,
    timeout=DEFAULT_TIMEOUT,
):
    """Evaluate a claim using candidate prompt V3."""

    claim, evidence = validate_judge_input(
        claim, evidence
    )

    prompt = build_judge_prompt(
        claim, evidence
    )

    started = perf_counter()

    raw_judgement = request_judgement(
        prompt,
        model=model,
        timeout=timeout,
    )

    judgement = validate_judgement(
        raw_judgement,
        evidence_count=len(evidence),
    )

    return {
        **judgement,
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "evidence_count": len(evidence),
        "attempts": 1,
        "latency_seconds": round(
            perf_counter() - started,
            6,
        ),
    }
