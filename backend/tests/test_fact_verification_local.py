"""Pruebas de verificación local (Wikipedia + NLI) sin API key."""

from __future__ import annotations

from agents.text import fact_lookup
from agents.text.evidence_retriever import EvidencePassage
from agents.text.fact_verifier import ClaimVerification
from core.schemas import ExternalFactStatus, TextEvidence, Claim


def test_local_fact_verification_without_api_key(monkeypatch, isolated_settings):
    settings = isolated_settings.model_copy(update={"enable_external_factcheck": True})
    # asegurar que no hay API key (por defecto vac?a)

    def fake_search(query, *, lang="es", limit=5, timeout=10.0):
        return [EvidencePassage(source="wikipedia", title="Prueba", url="https://es.wikipedia.org/wiki/Prueba", snippet="La afirmación es correcta según la evidencia.", score=0.9)]

    def fake_verify(claim, passages, *, model_name, min_support, min_refute, device="cpu"):
        return ClaimVerification(claim=claim, verdict="supported", confidence=0.91, evidence=passages, rationale="apoyo", model=model_name)

    monkeypatch.setattr("agents.text.evidence_retriever.search_wikipedia", fake_search)
    monkeypatch.setattr("agents.text.fact_verifier.verify_claim_with_nli", fake_verify)

    text = TextEvidence(claims=[Claim(text="La afirmación es correcta", verifiable=True)])
    evidence = fact_lookup.lookup_external_evidence(text, settings)

    assert evidence.status == ExternalFactStatus.TRUE
    assert evidence.checked_claims == 1
    assert evidence.fact_check_hits
    assert evidence.fact_check_hits[0].url == "https://es.wikipedia.org/wiki/Prueba"
    assert any("supported" in (hit.rating or "") for hit in evidence.fact_check_hits)
