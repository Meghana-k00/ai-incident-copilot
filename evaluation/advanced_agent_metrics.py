"""Deterministic evaluation of structured agent outputs."""

from collections import Counter
from collections.abc import Mapping


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _mapping(value):
    if hasattr(value, "model_dump"):
        value = value.model_dump()

    if not isinstance(value, Mapping):
        raise ValueError("Agent output must be a mapping.")

    return value


def _rows(output, field):
    if output is None:
        return None

    value = _mapping(output).get(field)

    if not isinstance(value, (list, tuple)):
        raise ValueError(f"Invalid agent output field: {field}")

    return [_mapping(item) for item in value]


def _identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Invalid identifier.")

    return value


def _boolean(record, field):
    value = record.get(field)

    if type(value) is not bool:
        raise ValueError(f"Invalid boolean field: {field}")

    return value


def _identifiers(rows, field):
    if rows is None:
        return None

    return Counter(
        _identifier(row.get(field))
        for row in rows
    )


def _identifier_summary(counts):
    if counts is None:
        return {
            "available": False,
            "identifier_count": None,
            "unique_identifier_count": None,
            "duplicate_identifier_count": None,
            "uniqueness_rate": None,
        }

    total = sum(counts.values())

    return {
        "available": True,
        "identifier_count": total,
        "unique_identifier_count": sum(
            count == 1 for count in counts.values()
        ),
        "duplicate_identifier_count": sum(
            count > 1 for count in counts.values()
        ),
        "uniqueness_rate": _rate(
            sum(count == 1 for count in counts.values()),
            total,
        ),
    }


def _reference_groups(rows):
    if rows is None:
        return None

    groups = []

    for row in rows:
        values = row.get("supporting_evidence_ids")

        if not isinstance(values, (list, tuple)):
            raise ValueError("Invalid evidence reference list.")

        groups.append([
            _identifier(value)
            for value in values
        ])

    return groups


def _reference_summary(groups, target_counts):
    if groups is None:
        return {
            "available": False,
            "reference_group_count": None,
            "empty_reference_group_count": None,
            "reference_count": None,
            "assessed_reference_count": 0,
            "valid_reference_count": None,
            "invalid_reference_count": None,
            "reference_integrity_rate": None,
            "assessment_coverage": None,
        }

    references = [
        value for group in groups for value in group
    ]

    total = len(references)

    if target_counts is None:
        assessed = 0
        valid = None
        invalid = None

    else:
        assessed = total
        valid = sum(
            target_counts.get(value, 0) == 1
            for value in references
        )
        invalid = assessed - valid

    return {
        "available": True,
        "reference_group_count": len(groups),
        "empty_reference_group_count": sum(
            not group for group in groups
        ),
        "reference_count": total,
        "assessed_reference_count": assessed,
        "valid_reference_count": valid,
        "invalid_reference_count": invalid,
        "reference_integrity_rate": (
            _rate(valid, assessed)
            if valid is not None else None
        ),
        "assessment_coverage": _rate(assessed, total),
    }


def _flag_summary(rows, field):
    if rows is None:
        return {
            "available": False,
            "record_count": None,
            "true_count": None,
            "true_rate": None,
        }

    values = [
        _boolean(row, field)
        for row in rows
    ]

    return {
        "available": True,
        "record_count": len(values),
        "true_count": sum(values),
        "true_rate": _rate(sum(values), len(values)),
    }



def _instruction_summary(rows, field):
    """Measure nonempty verification instruction coverage."""

    if rows is None:
        return {
            "available": False,
            "record_count": None,
            "nonempty_instruction_count": None,
            "instruction_coverage_rate": None,
        }

    instructions = []

    for row in rows:
        value = row.get(field)

        if not isinstance(value, str):
            raise ValueError(
                f"Invalid verification instruction field: {field}"
            )

        instructions.append(bool(value.strip()))

    return {
        "available": True,
        "record_count": len(instructions),
        "nonempty_instruction_count": sum(instructions),
        "instruction_coverage_rate": _rate(
            sum(instructions),
            len(instructions),
        ),
    }


def _normalize_text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Invalid source text.")

    return " ".join(value.split()).casefold()


def _excerpt_summary(observations, source_texts):
    if observations is None or source_texts is None:
        return {
            "available": False,
            "assessed_excerpt_count": 0,
            "matched_excerpt_count": None,
            "unmatched_excerpt_count": None,
            "excerpt_match_rate": None,
        }

    if not isinstance(source_texts, (list, tuple)):
        raise ValueError("Source texts must be a list or tuple.")

    if not source_texts:
        raise ValueError("Source texts cannot be empty.")

    normalized_sources = [
        _normalize_text(text)
        for text in source_texts
    ]

    excerpts = [
        _normalize_text(row.get("source_excerpt"))
        for row in observations
    ]

    matched = sum(
        any(
            excerpt in source
            for source in normalized_sources
        )
        for excerpt in excerpts
    )

    return {
        "available": True,
        "assessed_excerpt_count": len(excerpts),
        "matched_excerpt_count": matched,
        "unmatched_excerpt_count": len(excerpts) - matched,
        "excerpt_match_rate": _rate(matched, len(excerpts)),
    }


def evaluate_agent_outputs(
    evidence=None,
    diagnosis=None,
    remediation=None,
    *,
    source_texts=None,
):
    """Measure structural agent output integrity.

    Missing outputs remain unavailable rather than being
    treated as successful, failed, or skipped executions.

    Reference integrity and excerpt matching do not establish
    semantic correctness.
    """

    observations = _rows(evidence, "observations")
    hypotheses = _rows(diagnosis, "hypotheses")
    diagnostic_checks = _rows(diagnosis, "diagnostic_checks")
    suggestions = _rows(remediation, "suggestions")

    evidence_ids = _identifiers(
        observations,
        "evidence_id",
    )

    hypothesis_ids = _identifiers(
        hypotheses,
        "hypothesis_id",
    )

    diagnosis_groups = None

    if diagnosis is not None:
        diagnosis_groups = (
            _reference_groups(hypotheses)
            + _reference_groups(diagnostic_checks)
        )

    remediation_groups = _reference_groups(suggestions)

    hypothesis_links = None

    if suggestions is not None:
        hypothesis_links = []

        for row in suggestions:
            if "related_hypothesis_id" not in row:
                raise ValueError(
                    "Missing related hypothesis field."
                )

            value = row["related_hypothesis_id"]

            hypothesis_links.append(
                [] if value is None
                else [_identifier(value)]
            )

    suspicious_instruction_detected = (
        None if evidence is None else _boolean(
            _mapping(evidence),
            "suspicious_instruction_detected",
        )
    )

    return {
        "output_availability": {
            "evidence": evidence is not None,
            "diagnosis": diagnosis is not None,
            "remediation": remediation is not None,
        },
        "evidence_identifiers": _identifier_summary(
            evidence_ids
        ),
        "hypothesis_identifiers": _identifier_summary(
            hypothesis_ids
        ),
        "source_excerpt_matching": _excerpt_summary(
            observations,
            source_texts,
        ),
        "diagnosis_evidence_references": _reference_summary(
            diagnosis_groups,
            evidence_ids,
        ),
        "remediation_evidence_references": _reference_summary(
            remediation_groups,
            evidence_ids,
        ),
        "remediation_hypothesis_references": _reference_summary(
            hypothesis_links,
            hypothesis_ids,
        ),
        "hypothesis_verification": _instruction_summary(
            hypotheses,
            "verification_required",
        ),
        "remediation_human_approval": _flag_summary(
            suggestions,
            "requires_human_approval",
        ),
        "suspicious_instruction_detected": (
            suspicious_instruction_detected
        ),
        "semantic_correctness_assessed": False,
        "execution_status_assessed": False,
    }
