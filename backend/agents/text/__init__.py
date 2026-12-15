"""Agentes de texto/PLN y contraste externo."""

from agents.text.text_pln_agent import TextPLNAgent
from agents.text.fact_lookup import lookup_external_evidence

__all__ = ["TextPLNAgent", "lookup_external_evidence"]
