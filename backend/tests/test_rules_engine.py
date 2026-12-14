"""Pruebas del motor determinista de fusion R0-R7."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.rules_engine import (
    RuleSignals,
    RuleThresholds,
    evaluate_rules,
    thresholds_from_settings,
)
from core.schemas import Hybridization, RuleId


def signals(**overrides) -> RuleSignals:
    base = {
        "s_aud": 0.10,
        "s_gen": 0.10,
        "s_man": 0.10,
        "lip_sync_score": 0.85,
        "face_coverage": 0.80,
        "audio_quality": 0.80,
        "real_scene": True,
    }
    base.update(overrides)
    return RuleSignals(**base)


@pytest.mark.parametrize(
    ("overrides", "expected_rule", "expected_hybrid"),
    [
        ({}, RuleId.R6, Hybridization.ORGANIC),
        ({"s_aud": 0.90}, RuleId.R1A, Hybridization.AUGMENTED),
        (
            {"s_aud": 0.90, "real_scene": False, "s_gen": 0.80},
            RuleId.R1B,
            Hybridization.SYNTHETIC,
        ),
        ({"s_gen": 0.90}, RuleId.R2, Hybridization.SYNTHETIC),
        ({"s_gen": 0.90, "s_man": 0.90}, RuleId.R3, Hybridization.SYNTHETIC),
        ({"s_man": 0.90, "s_gen": 0.20}, RuleId.R4, Hybridization.AUGMENTED),
        (
            {"s_aud": 0.90, "s_man": 0.90, "s_gen": 0.20},
            RuleId.R5,
            Hybridization.AUGMENTED,
        ),
        (
            {"s_aud": 0.90, "s_man": 0.20, "lip_sync_score": 0.20},
            RuleId.R5,
            Hybridization.AUGMENTED,
        ),
        (
            # Zona gris: generación/manipulación entre umbrales medio y alto.
            {"s_aud": 0.10, "s_gen": 0.515, "s_man": 0.50, "real_scene": None},
            RuleId.R7,
            Hybridization.INCONCLUSIVE,
        ),
    ],
)
def test_rule_selection(overrides, expected_rule, expected_hybrid):
    decision = evaluate_rules(signals(**overrides), RuleThresholds())
    assert decision.rule_id == expected_rule
    assert decision.hybridization == expected_hybrid
    assert 0.0 <= decision.confidence <= 1.0


def test_r0_without_face_or_audio_requires_review():
    decision = evaluate_rules(
        RuleSignals(face_coverage=0.0, audio_quality=0.0, s_aud=None),
        RuleThresholds(),
    )
    assert decision.rule_id == RuleId.R0
    assert decision.hybridization == Hybridization.INCONCLUSIVE
    assert decision.requires_human_review is True
    assert "no_usable_face" in decision.evidence_tags
    assert "no_analyzable_audio" in decision.evidence_tags


def test_r0_critical_model_failure():
    decision = evaluate_rules(signals(critical_failure=True), RuleThresholds())
    assert decision.rule_id == RuleId.R0
    assert "critical_model_failure" in decision.evidence_tags


def test_r4_does_not_absorb_combined_audio_plus_visual_edit():
    decision = evaluate_rules(
        signals(s_man=0.91, s_gen=0.20, s_aud=0.92), RuleThresholds()
    )
    assert decision.rule_id == RuleId.R5
    assert "synthetic_voice" in decision.evidence_tags
    assert "facial_manipulation" in decision.evidence_tags
    assert "visual_edit" in decision.evidence_tags


def test_r3_sets_augmented_as_secondary():
    decision = evaluate_rules(signals(s_gen=0.95, s_man=0.90), RuleThresholds())
    assert decision.rule_id == RuleId.R3
    assert decision.secondary_hybridization == Hybridization.AUGMENTED


def test_r7_flags_gray_zone_and_contradiction():
    decision = evaluate_rules(
        signals(
            s_aud=0.60,
            s_gen=0.515,
            s_man=0.50,
            lip_sync_score=0.20,
            contradictory_signals=True,
            real_scene=None,
        ),
        RuleThresholds(),
    )
    assert decision.rule_id == RuleId.R7
    assert decision.gray_zone is True
    assert decision.requires_human_review is True
    assert "contradicción entre modalidades" in decision.explanation


def test_threshold_boundaries_are_inclusive_for_high():
    th = RuleThresholds()
    decision = evaluate_rules(signals(s_gen=th.tau_gen_alto, s_man=0.10), th)
    assert decision.rule_id == RuleId.R2
    low = evaluate_rules(
        signals(s_gen=th.tau_gen_alto - 0.001, s_man=0.10, real_scene=None), th
    )
    assert low.rule_id == RuleId.R7


def test_rule_engine_is_deterministic():
    first = evaluate_rules(signals(s_aud=0.90), RuleThresholds())
    second = evaluate_rules(signals(s_aud=0.90), RuleThresholds())
    assert first.model_dump() == second.model_dump()


def test_thresholds_from_settings_adapter():
    fake = SimpleNamespace(
        tau_medio=0.40,
        tau_alto=0.80,
        min_face_coverage=0.20,
        min_audio_quality=0.25,
        lip_sync_threshold=0.55,
        confidence_low_threshold=0.60,
    )
    thresholds = thresholds_from_settings(fake)
    assert thresholds.tau_medio == 0.40
    assert thresholds.tau_alto == 0.80
    assert thresholds.confidence_low_threshold == 0.60


@pytest.mark.parametrize("real_scene", [None, False])
def test_organic_requires_a_real_forensic_backend(real_scene):
    # Sin un detector forense real, las puntuaciones bajas no autorizan R6.
    decision = evaluate_rules(signals(real_scene=real_scene), RuleThresholds())
    assert decision.rule_id != RuleId.R6
    assert decision.hybridization != Hybridization.ORGANIC

