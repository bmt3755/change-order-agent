"""
Citation check tests — offline. A scope ruling must cite text that really is in
the contract sections the model was shown. An empty or invented citation must
send the change order to a human (pipeline AWAITING_REVIEW, which the confidence
gate halts on). The model's LLM call is stubbed, so no tokens are spent.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

_CONTRACT = (Path(__file__).parent / "data" / "sample_contract.txt").read_text(encoding="utf-8")

# Quoted from a real live run: the model wrote "All electrical work" where the
# contract says "Any electrical work". A faithful quote like this must pass.
_LIVE_RUN_CITATION = (
    "All electrical work required for specialized medical equipment rooms — including MRI "
    "suites, CT scan rooms, and surgical theaters — is explicitly EXCLUDED from the base "
    "scope and shall be treated as a change order requiring owner approval regardless of "
    "dollar amount, due to the specialized shielding and power requirements involved."
)
_INVENTED_CITATION = (
    "All work in nurse stations, including receptacles and conduit, is excluded from "
    "the base scope and requires owner approval."
)


def _make_state():
    from change_order_agent.state.change_order_state import (
        ChangeOrderInput, ChangeOrderState, ExtractionOutput, RetrievalOutput,
    )
    return ChangeOrderState(
        input=ChangeOrderInput(
            co_id="CO-CITE-001",
            project_id="PROJ-001",
            org_id="ORG-001",
            submitted_by="Pacific Electrical Contractors Inc.",
            submission_timestamp=datetime.now(timezone.utc),
            contract_version="v1.0",
            cache_version="v1.0",
            raw_document="raw",
            redacted_document="raw",
        ),
        extraction=ExtractionOutput(
            work_type="electrical",
            subcontractor_name="Pacific Electrical Contractors Inc.",
            dollar_amount_requested=24500,
            description="12 new receptacles at the Floor 3 nurse station",
        ),
        retrieval=RetrievalOutput(contract_sections=[_CONTRACT]),
    )


def _run_with_citation(monkeypatch, citation: str):
    import change_order_agent.agents.scope_analysis_agent as scope

    fake = scope._ScopeAnalysisResult(
        scope_ruling="IN_SCOPE",
        confidence_score=0.9,
        contract_clause_cited=citation,
        reasoning="Nurse stations are not named in the clause 3.2 exclusion.",
    )
    monkeypatch.setattr(scope, "_try_scope_analysis", lambda state, co_id: fake)
    return scope.run_scope_analysis_agent(_make_state())


# --- the matching rule -------------------------------------------------------

def test_faithful_quote_with_one_word_changed_is_grounded():
    from change_order_agent.agents.scope_analysis_agent import (
        CITATION_MATCH_THRESHOLD, citation_grounding_score,
    )
    assert citation_grounding_score(_LIVE_RUN_CITATION, [_CONTRACT]) >= CITATION_MATCH_THRESHOLD


@pytest.mark.parametrize("citation", [
    _INVENTED_CITATION,
    "Section 9.4: Owner shall pay for all furniture-related electrical revisions.",
    "",
    "   ",
])
def test_invented_or_empty_citation_is_not_grounded(citation):
    from change_order_agent.agents.scope_analysis_agent import (
        CITATION_MATCH_THRESHOLD, citation_grounding_score,
    )
    assert citation_grounding_score(citation, [_CONTRACT]) < CITATION_MATCH_THRESHOLD


# --- the agent's behaviour ---------------------------------------------------

def test_grounded_citation_lets_the_pipeline_continue(monkeypatch):
    from change_order_agent.state.change_order_state import PipelineStatus
    update = _run_with_citation(monkeypatch, _LIVE_RUN_CITATION)

    assert update["scope_analysis"].citation_verified is True
    assert update["pipeline"].status == PipelineStatus.RUNNING


@pytest.mark.parametrize("citation", [_INVENTED_CITATION, ""])
def test_invented_or_empty_citation_sends_the_co_to_a_human(monkeypatch, citation):
    from change_order_agent.graph.graph import _gate_after_scope
    from change_order_agent.state.change_order_state import PipelineStatus

    update = _run_with_citation(monkeypatch, citation)

    assert update["scope_analysis"].citation_verified is False
    assert update["pipeline"].status == PipelineStatus.AWAITING_REVIEW
    assert "cited clause could not be found" in update["pipeline"].error_message

    # And the confidence gate really does halt it — even at 90% confidence.
    halted = _make_state().model_copy(update=update)
    assert _gate_after_scope(halted) == "halt"
