from datetime import datetime, timedelta, timezone

import pytest

from memorymesh.decision_support import (
    AttributeDecayPolicy,
    DecayCategory,
    DecayMode,
    ScoreCalculator,
    ScoreStatus,
)
from memorymesh.decision_support.attribute_decay_policy import AttributeDecayRule


NOW = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("attribute", "category", "mode", "half_life"),
    [
        ("python_version", DecayCategory.FAST, DecayMode.HALF_LIFE, 30),
        ("ip_address", DecayCategory.FAST, DecayMode.HALF_LIFE, 30),
        ("database", DecayCategory.MODERATE, DecayMode.HALF_LIFE, 180),
        ("cloud_provider", DecayCategory.MODERATE, DecayMode.HALF_LIFE, 180),
        ("founding_date", DecayCategory.STABLE, DecayMode.NO_DECAY, None),
    ],
)
def test_default_attribute_categories(attribute, category, mode, half_life):
    resolution = AttributeDecayPolicy().resolve(attribute)
    assert resolution.category == category
    assert resolution.mode == mode
    assert resolution.half_life_days == half_life


def test_attribute_decay_policy_is_configurable():
    policy = AttributeDecayPolicy({"custom_fact": AttributeDecayRule(DecayCategory.FAST, 10)})
    assert policy.resolve("custom fact").half_life_days == 10
    assert policy.resolve("python_version").mode == DecayMode.UNCONFIGURED


def test_invalid_decay_configuration_is_rejected():
    with pytest.raises(ValueError, match="positive half-life"):
        AttributeDecayRule(DecayCategory.FAST, 0)
    with pytest.raises(ValueError, match="no half-life"):
        AttributeDecayRule(DecayCategory.STABLE, 20)


def test_exponential_decay_halves_score_after_one_half_life():
    memory = {
        "attribute": "python_version",
        "trust_score": 0.8,
        "valid_from": NOW - timedelta(days=30),
    }
    result = ScoreCalculator().calculate_old(memory, as_of=NOW)
    assert result.status == ScoreStatus.AVAILABLE
    assert result.score == pytest.approx(0.4)
    assert result.age_days == pytest.approx(30)
    assert result.timestamp_field == "valid_from"


def test_moderate_decay_uses_configured_180_day_half_life():
    memory = {"attribute": "database", "trust_score": 0.6, "valid_from": NOW - timedelta(days=180)}
    result = ScoreCalculator().calculate_old(memory, as_of=NOW)
    assert result.score == pytest.approx(0.3)


def test_stable_attribute_keeps_source_trust_without_timestamp():
    result = ScoreCalculator().calculate_old({"attribute": "founding_date", "trust_score": 0.73}, as_of=NOW)
    assert result.status == ScoreStatus.AVAILABLE
    assert result.score == pytest.approx(0.73)
    assert result.decay_mode == DecayMode.NO_DECAY
    assert result.timestamp_used is None


def test_unknown_attribute_has_explicit_unconfigured_outcome():
    result = ScoreCalculator().calculate_old({"attribute": "custom_property", "trust_score": 0.7}, as_of=NOW)
    assert result.status == ScoreStatus.UNKNOWN_ATTRIBUTE
    assert result.score is None
    assert result.decay_mode == DecayMode.UNCONFIGURED


def test_missing_trust_is_not_treated_as_zero():
    result = ScoreCalculator().calculate_old(
        {"attribute": "python_version", "valid_from": NOW - timedelta(days=1)}, as_of=NOW
    )
    assert result.status == ScoreStatus.MISSING_TRUST
    assert result.score is None


def test_missing_timestamp_does_not_fall_back_to_current_time():
    result = ScoreCalculator().calculate_old({"attribute": "python_version", "trust_score": 0.8}, as_of=NOW)
    assert result.status == ScoreStatus.MISSING_TIMESTAMP
    assert result.score is None


def test_recorded_at_is_fallback_when_valid_from_is_missing():
    result = ScoreCalculator().calculate_old(
        {"attribute": "python_version", "trust_score": 0.8, "valid_from": None,
         "recorded_at": NOW - timedelta(days=30)},
        as_of=NOW,
    )
    assert result.score == pytest.approx(0.4)
    assert result.timestamp_field == "recorded_at"


def test_future_timestamp_is_reported_without_increasing_or_guessing_score():
    result = ScoreCalculator().calculate_old(
        {"attribute": "python_version", "trust_score": 0.8, "valid_from": NOW + timedelta(days=2)},
        as_of=NOW,
    )
    assert result.status == ScoreStatus.FUTURE_TIMESTAMP
    assert result.score is None
    assert result.age_days == pytest.approx(-2)


def test_timezone_aware_values_are_normalized_to_utc_for_age():
    offset_now = NOW.astimezone(timezone(timedelta(hours=5, minutes=30)))
    offset_start = (NOW - timedelta(days=30)).astimezone(timezone(timedelta(hours=-4)))
    result = ScoreCalculator().calculate_old(
        {"attribute": "python_version", "trust_score": 0.8, "valid_from": offset_start},
        as_of=offset_now,
    )
    assert result.score == pytest.approx(0.4)
    assert result.timestamp_used.tzinfo == timezone.utc


def test_naive_datetimes_are_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        ScoreCalculator().calculate_old(
            {"attribute": "python_version", "trust_score": 0.8, "valid_from": datetime(2026, 12, 1)},
            as_of=NOW,
        )


def test_new_fact_score_is_exact_source_trust():
    calculator = ScoreCalculator()
    assert calculator.calculate_new(0.95).score == pytest.approx(0.95)
    assert calculator.calculate_new({"trust_score": 0.5}).score == pytest.approx(0.5)


def test_missing_new_source_trust_is_explicit():
    result = ScoreCalculator().calculate_new({"trust_score": None})
    assert result.status == ScoreStatus.MISSING_TRUST
    assert result.score is None


@pytest.mark.parametrize("trust", [-0.01, 1.01, float("nan"), True])
def test_invalid_trust_is_rejected(trust):
    with pytest.raises(ValueError, match="between 0 and 1"):
        ScoreCalculator().calculate_new(trust)
