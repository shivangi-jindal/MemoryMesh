from datetime import date, datetime, timezone

import pytest

from memorymesh.relationship_detection import DetectionPipeline, Relationship
from memorymesh.relationship_detection.schemas import CheckResult
from memorymesh.retrieval.schemas import MemoryRecord, RankedCandidate, RetrievalResult
from memorymesh.schemas.memory import ExtractedFact, FactCertainty


def fact(
    memory_id="M_NEW", source_id="S_NEW", subject="Server A", attribute="python_version",
    value="3.12", context=None, valid_from="2026-01-01T00:00:00+00:00", valid_until=None,
):
    return ExtractedFact(
        memory_id=memory_id,
        text=f"{subject} uses {value}",
        subject=subject,
        attribute=attribute,
        value=value,
        context=context if context is not None else {"environment": "production"},
        valid_from=valid_from,
        valid_until=valid_until,
        source_id=source_id,
    )


def memory(
    memory_id="M_OLD", source_id="S_OLD", subject="Server A", attribute="python_version",
    value="3.10", context=None, valid_from=datetime(2026, 1, 1, tzinfo=timezone.utc),
    valid_until=None,
):
    return MemoryRecord(
        memory_id=memory_id,
        text=f"{subject} uses {value} in another wording",
        subject=subject,
        attribute=attribute,
        value=value,
        context=context if context is not None else {"environment": "production"},
        valid_from=valid_from,
        valid_until=valid_until,
        source_id=source_id,
        source_type="deployment-log",
        source_ref=f"ref/{source_id}",
        trust_score=0.8,
        event_date=date(2026, 1, 1),
        received_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


def candidate(existing, score=0.8):
    return RankedCandidate(
        memory=existing,
        matched_by=["entity"],
        semantic_similarity=0.8,
        context_match="match",
        relevance_score=score,
    )


def run(new_fact, *existing):
    retrieval = RetrievalResult(
        candidates=[candidate(item, score=1 / (index + 1)) for index, item in enumerate(existing)],
        top_k=1,
        total_unique_candidates=len(existing),
    )
    return DetectionPipeline().compare(new_fact, retrieval)


def test_same_entity_attribute_context_and_overlapping_values_contradict():
    result = run(fact(), memory())
    comparison = result.comparisons[0]
    assert comparison.relationship == Relationship.CONTRADICTION
    assert comparison.checks.entity == CheckResult.MATCH
    assert comparison.checks.attribute == CheckResult.MATCH
    assert comparison.checks.context == CheckResult.MATCH
    assert comparison.checks.value == CheckResult.INCOMPATIBLE
    assert comparison.checks.temporal == CheckResult.OVERLAP
    assert comparison.existing_memory_id == "M_OLD"
    assert comparison.existing_source_id == "S_OLD"
    assert comparison.existing_source.source_type == "deployment-log"
    assert comparison.existing_source.source_ref == "ref/S_OLD"
    assert comparison.existing_source.trust_score == pytest.approx(0.8)
    assert comparison.existing_source.event_date == "2026-01-01"
    assert comparison.existing_source.received_at.startswith("2026-01-01T00:00:00")


def test_incompatible_value_overlap_with_open_incoming_end_is_contradiction():
    existing = memory(
        value="3.11",
        valid_from=datetime(2026, 11, 15, tzinfo=timezone.utc),
        valid_until=datetime(2026, 12, 10, tzinfo=timezone.utc),
    )
    incoming = fact(value="3.12", valid_from="2026-12-01T00:00:00+00:00", valid_until=None)

    comparison = run(incoming, existing).comparisons[0]

    assert comparison.checks.temporal == CheckResult.OVERLAP
    assert comparison.relationship == Relationship.CONTRADICTION


def test_incompatible_value_overlap_with_open_existing_end_is_contradiction():
    existing = memory(
        value="3.11",
        valid_from=datetime(2026, 11, 15, tzinfo=timezone.utc),
        valid_until=None,
    )
    incoming = fact(
        value="3.12",
        valid_from="2026-12-01T00:00:00+00:00",
        valid_until="2026-12-10T00:00:00+00:00",
    )

    comparison = run(incoming, existing).comparisons[0]

    assert comparison.checks.temporal == CheckResult.OVERLAP
    assert comparison.relationship == Relationship.CONTRADICTION


@pytest.mark.parametrize(
    ("incoming_from", "incoming_until", "existing_from", "existing_until"),
    [
        (
            "2026-12-01T00:00:00+00:00", None,
            datetime(2026, 11, 15, tzinfo=timezone.utc),
            datetime(2026, 12, 1, tzinfo=timezone.utc),
        ),
        (
            "2026-11-15T00:00:00+00:00", "2026-12-01T00:00:00+00:00",
            datetime(2026, 12, 1, tzinfo=timezone.utc), None,
        ),
    ],
)
def test_intervals_touching_at_boundary_are_non_overlapping(
    incoming_from, incoming_until, existing_from, existing_until
):
    existing = memory(
        value="3.11", valid_from=existing_from, valid_until=existing_until
    )
    incoming = fact(
        value="3.12", valid_from=incoming_from, valid_until=incoming_until
    )

    comparison = run(incoming, existing).comparisons[0]

    assert comparison.checks.temporal == CheckResult.NON_OVERLAP
    assert comparison.relationship == Relationship.RELATED


def test_same_values_with_overlapping_validity_are_consistent():
    existing = memory(
        value="3.12",
        valid_from=datetime(2026, 11, 15, tzinfo=timezone.utc),
        valid_until=datetime(2026, 12, 10, tzinfo=timezone.utc),
    )
    incoming = fact(value="3.12", valid_from="2026-12-01T00:00:00+00:00")

    comparison = run(incoming, existing).comparisons[0]

    assert comparison.checks.temporal == CheckResult.OVERLAP
    assert comparison.relationship == Relationship.CONSISTENT


def test_incompatible_values_with_overlapping_dates_but_different_contexts_are_related():
    existing = memory(
        value="3.11",
        context={"environment": "staging"},
        valid_from=datetime(2026, 11, 15, tzinfo=timezone.utc),
        valid_until=datetime(2026, 12, 10, tzinfo=timezone.utc),
    )
    incoming = fact(value="3.12", valid_from="2026-12-01T00:00:00+00:00")

    comparison = run(incoming, existing).comparisons[0]

    assert comparison.checks.temporal == CheckResult.OVERLAP
    assert comparison.checks.context == CheckResult.DIFFERENT
    assert comparison.relationship == Relationship.RELATED


def test_same_structured_fact_with_different_text_is_consistent():
    existing = memory(value="PostgreSQL", attribute="database", valid_from=None)
    new = fact(value="Postgres", attribute="database", valid_from=None)
    assert run(new, existing).comparisons[0].relationship == Relationship.CONSISTENT


def test_same_entity_different_attribute_is_related():
    result = run(fact(), memory(attribute="memory", value="16 GB"))
    assert result.comparisons[0].relationship == Relationship.RELATED


def test_different_entities_are_unrelated():
    result = run(fact(subject="Server A"), memory(subject="Server B"))
    assert result.comparisons[0].relationship == Relationship.UNRELATED


def test_equal_empty_contexts_match_when_values_conflict():
    result = run(fact(context={}), memory(context={}))
    assert result.comparisons[0].relationship == Relationship.CONTRADICTION
    assert result.comparisons[0].checks.context == CheckResult.MATCH


def test_equal_values_with_unknown_context_are_consistent():
    result = run(
        fact(value="3.12", context={}),
        memory(value="3.12", context={}),
    )
    comparison = result.comparisons[0]
    assert comparison.checks.context == CheckResult.MATCH
    assert comparison.checks.value == CheckResult.EQUAL
    assert comparison.relationship == Relationship.CONSISTENT


def test_missing_dates_and_conflicting_values_are_uncertain():
    result = run(fact(valid_from=None), memory(valid_from=None))
    assert result.comparisons[0].relationship == Relationship.UNCERTAIN


def test_historical_end_only_fact_has_unknown_temporal_relation_not_invalid_interval():
    incoming = fact(
        value="3.12",
        valid_from=None,
        valid_until="2026-12-05T00:00:00+00:00",
    )
    result = run(incoming, memory(value="3.10"))

    assert result.comparisons[0].checks.temporal == CheckResult.UNKNOWN
    assert result.comparisons[0].relationship == Relationship.UNCERTAIN
    assert result.comparisons[0].checks.temporal == CheckResult.UNKNOWN


def test_non_overlapping_validity_is_related():
    old = memory(
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        valid_until=datetime(2025, 12, 31, tzinfo=timezone.utc),
    )
    new = fact(valid_from="2026-01-01T00:00:00+00:00")
    result = run(new, old)
    assert result.comparisons[0].relationship == Relationship.RELATED
    assert result.comparisons[0].checks.temporal == CheckResult.NON_OVERLAP


def test_missing_entity_is_uncertain():
    new = fact(subject="")
    assert run(new, memory()).comparisons[0].relationship == Relationship.UNCERTAIN


def test_different_environments_are_not_contradictions():
    result = run(
        fact(context={"environment": "production"}),
        memory(context={"environment": "staging"}),
    )
    assert result.comparisons[0].relationship == Relationship.RELATED
    assert result.comparisons[0].checks.context == CheckResult.DIFFERENT


def test_duplicate_facts_from_different_sources_remain_separate_comparisons():
    result = run(
        fact(value="3.12"),
        memory(memory_id="M1", source_id="S1", value="3.12", valid_from=None),
        memory(memory_id="M2", source_id="S2", value="3.12", valid_from=None),
    )
    assert len(result.comparisons) == 2
    assert [(c.existing_memory_id, c.existing_source_id) for c in result.comparisons] == [("M1", "S1"), ("M2", "S2")]


def test_all_candidates_are_compared_even_beyond_top_k():
    candidates = [memory(memory_id=f"M{i:02}", source_id=f"S{i:02}", value="3.12" if i < 14 else "3.10", valid_from=None) for i in range(20)]
    result = run(fact(valid_from=None), *candidates)
    assert len(result.comparisons) == 20
    assert result.comparisons[14].existing_memory_id == "M14"
    assert result.comparisons[14].relationship == Relationship.UNCERTAIN


def test_empty_candidate_list_returns_empty_comparisons():
    result = run(fact())
    assert result.comparisons == []


def test_uncertain_fact_does_not_receive_candidate_relationships():
    incoming = fact()
    incoming.certainty = FactCertainty.UNCERTAIN

    result = run(incoming, memory())

    assert result.comparisons == []
    assert result.new_memory_id == "M_NEW"
    assert result.new_source_id == "S_NEW"


def test_null_value_is_uncertain():
    new = fact(value="")
    result = run(new, memory(value="3.10"))
    assert result.comparisons[0].relationship == Relationship.UNCERTAIN
    assert result.comparisons[0].checks.value == CheckResult.UNKNOWN


def test_invalid_dates_are_rejected():
    with pytest.raises(ValueError, match="Invalid validity date"):
        run(fact(valid_from="not-a-date"), memory())


def test_reversed_date_interval_is_rejected():
    with pytest.raises(ValueError, match="earlier than valid_from"):
        run(fact(valid_from="2026-02-01", valid_until="2026-01-01"), memory())


def test_unknown_attribute_differences_are_uncertain_not_assumed_conflicting():
    result = run(fact(attribute="installed_packages", value="nginx"), memory(attribute="installed_packages", value="redis"))
    assert result.comparisons[0].relationship == Relationship.UNCERTAIN
    assert result.comparisons[0].checks.value == CheckResult.UNKNOWN
