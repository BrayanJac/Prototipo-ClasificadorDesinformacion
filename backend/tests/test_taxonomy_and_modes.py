"""Pruebas de taxonomia First Draft y de la diferencia As-Is vs To-Be."""

from __future__ import annotations

from core.schemas import (
    ExternalFactStatus,
    FirstDraftCategory,
    Hybridization,
    Mode,
)
from core.taxonomy import (
    ALLOWED_BY_HYBRIDIZATION,
    CATEGORY_DEFINITIONS,
    ClassificationSignals,
    allowed_categories,
    classify_category,
)


def base_signals(**overrides) -> ClassificationSignals:
    values = {
        "s_man": 0.90,
        "s_gen": 0.90,
        "s_aud": 0.10,
        "lip_sync_score": 0.80,
        "face_coverage": 0.85,
        "audio_quality": 0.85,
        "has_real_base": True,
        "coverage_sufficient": True,
        "external_status": ExternalFactStatus.NOT_FOUND,
        "flags": {},
    }
    values.update(overrides)
    return ClassificationSignals(**values)


def test_first_draft_has_eight_categories():
    assert len(CATEGORY_DEFINITIONS) == 8
    assert set(CATEGORY_DEFINITIONS) == set(FirstDraftCategory)


def test_as_is_maps_facial_manipulation_directly():
    decision = classify_category(Mode.AS_IS, None, base_signals())
    assert decision.category == FirstDraftCategory.MANIPULATED
    assert decision.compatibility_adjustment is None
    assert decision.requires_human_review is False


def test_synthetic_cannot_be_manipulated_in_to_be():
    decision = classify_category(
        Mode.TO_BE, Hybridization.SYNTHETIC, base_signals()
    )
    assert decision.category == FirstDraftCategory.FABRICATED
    assert decision.compatibility_adjustment == FirstDraftCategory.MANIPULATED
    assert any("no se permite" in note for note in decision.constraints_applied)
    assert any("base real" in note for note in decision.constraints_applied)


def test_augmented_can_be_manipulated_in_to_be():
    decision = classify_category(
        Mode.TO_BE, Hybridization.AUGMENTED, base_signals()
    )
    assert decision.category == FirstDraftCategory.MANIPULATED
    assert decision.compatibility_adjustment is None


def test_organic_rejects_fabricated_category():
    decision = classify_category(
        Mode.TO_BE,
        Hybridization.ORGANIC,
        base_signals(s_man=0.10, s_gen=0.90, s_aud=0.10),
    )
    assert decision.category == FirstDraftCategory.MISLEADING
    assert decision.compatibility_adjustment == FirstDraftCategory.FABRICATED


def test_organic_with_false_external_evidence_uses_false_context():
    decision = classify_category(
        Mode.TO_BE,
        Hybridization.ORGANIC,
        base_signals(
            s_man=0.10,
            s_gen=0.10,
            s_aud=0.10,
            external_status=ExternalFactStatus.FALSE,
        ),
    )
    assert decision.category == FirstDraftCategory.FALSE_CONTEXT


def test_inconclusive_preserves_candidate_and_forces_review():
    decision = classify_category(
        Mode.TO_BE,
        Hybridization.INCONCLUSIVE,
        base_signals(s_man=0.80, s_gen=0.60, s_aud=0.60),
    )
    assert decision.category == FirstDraftCategory.MANIPULATED
    assert decision.confidence <= 0.49
    assert decision.requires_human_review is True
    assert any("inconclusa" in note for note in decision.constraints_applied)


def test_satire_and_impersonation_flags_take_priority():
    satire = classify_category(
        Mode.TO_BE, Hybridization.SYNTHETIC, base_signals(flags={"satire": True})
    )
    assert satire.category == FirstDraftCategory.SATIRE
    impostor = classify_category(
        Mode.TO_BE,
        Hybridization.SYNTHETIC,
        base_signals(flags={"impersonation": True}),
    )
    assert impostor.category == FirstDraftCategory.IMPOSTOR


def test_insufficient_coverage_caps_confidence_and_requires_review():
    decision = classify_category(
        Mode.AS_IS,
        None,
        base_signals(
            s_man=0.10,
            s_gen=0.10,
            s_aud=0.10,
            coverage_sufficient=False,
            face_coverage=0.0,
        ),
    )
    assert decision.confidence <= 0.50
    assert decision.requires_human_review is True
    assert any("Cobertura insuficiente" in part for part in [decision.rationale])


def test_confidence_is_lower_in_to_be_when_rule_is_inconclusive():
    as_is = classify_category(Mode.AS_IS, None, base_signals(s_man=0.10, s_gen=0.10, s_aud=0.10))
    to_be = classify_category(
        Mode.TO_BE,
        Hybridization.INCONCLUSIVE,
        base_signals(s_man=0.10, s_gen=0.10, s_aud=0.10),
    )
    assert to_be.confidence <= as_is.confidence


def test_allowed_categories_sets():
    assert allowed_categories(Hybridization.SYNTHETIC) == frozenset(
        {
            FirstDraftCategory.SATIRE,
            FirstDraftCategory.IMPOSTOR,
            FirstDraftCategory.FABRICATED,
        }
    )
    assert FirstDraftCategory.FABRICATED not in ALLOWED_BY_HYBRIDIZATION[
        Hybridization.AUGMENTED
    ]
    assert FirstDraftCategory.FABRICATED not in ALLOWED_BY_HYBRIDIZATION[
        Hybridization.ORGANIC
    ]
    assert (
        FirstDraftCategory.MANIPULATED
        not in ALLOWED_BY_HYBRIDIZATION[Hybridization.SYNTHETIC]
    )
