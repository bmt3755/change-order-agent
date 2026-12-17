"""
Graph flow tests — offline. They run the REAL graph wiring (gate, parallel
windows, halt node, await-review node, human-in-the-loop interrupt) with the
LLM/vector-store nodes replaced by stubs, an in-memory checkpointer, and a temp
audit database. Covers:
  - a paused CO shows AWAITING_REVIEW, then COMPLETE after approval
  - a rejected CO is HALTED and cannot later be approved
  - a CO halted at the confidence gate still gets an audit row
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest


def _state(co_id: str):
    from change_order_agent.state.change_order_state import ChangeOrderInput, ChangeOrderState
    return ChangeOrderState(
        input=ChangeOrderInput(
            co_id=co_id,
            project_id="PROJ-001",
            org_id="ORG-001",
            submitted_by="Pacific Electrical Contractors Inc.",
            submission_timestamp=datetime.now(timezone.utc),
            contract_version="v1.0",
            cache_version="v1.0",
            raw_document="raw",
        )
    )


@pytest.fixture
def offline_app(monkeypatch, tmp_path):
    """Return a factory: offline_app(confidence) -> (run module, audit db path)."""
    from langgraph.checkpoint.memory import MemorySaver

    import change_order_agent.agents.output_assembly_agent as assembly
    import change_order_agent.graph.graph as graph_mod
    import change_order_agent.graph.run as run_mod
    import change_order_agent.utils.audit_logger as audit
    from change_order_agent.state.change_order_state import (
        CostEstimationOutput, ExtractionOutput, RetrievalOutput,
        ScopeAnalysisOutput, ScopeRuling,
    )

    db = str(tmp_path / "audit.db")
    monkeypatch.setattr(audit, "AUDIT_DB_PATH", db)
    monkeypatch.setattr(assembly, "_try_llm_draft", lambda *a, **k: None)  # template, no LLM

    def build(confidence: float):
        monkeypatch.setattr(graph_mod, "run_redaction", lambda s: {
            "input": s.input.model_copy(update={"redacted_document": "redacted"}),
        })
        monkeypatch.setattr(graph_mod, "run_extraction_agent", lambda s: {
            "extraction": ExtractionOutput(
                work_type="electrical",
                subcontractor_name="Pacific Electrical Contractors Inc.",
                dollar_amount_requested=24500,
                description="12 new receptacles at the Floor 3 nurse station",
            ),
        })
        monkeypatch.setattr(graph_mod, "run_retrieval_agent", lambda s: {
            "retrieval": RetrievalOutput(contract_sections=["3.2 ELECTRICAL WORK ..."]),
        })
        monkeypatch.setattr(graph_mod, "run_cost_estimation_agent", lambda s: {
            "cost_estimation": CostEstimationOutput(estimated_cost_low=24000, estimated_cost_high=28500),
        })
        monkeypatch.setattr(graph_mod, "run_scope_analysis_agent", lambda s: {
            "scope_analysis": ScopeAnalysisOutput(
                scope_ruling=ScopeRuling.IN_SCOPE,
                confidence_score=confidence,
                contract_clause_cited="3.2 ELECTRICAL WORK ...",
                citation_verified=True,
            ),
        })
        app = graph_mod.build_graph().compile(
            checkpointer=MemorySaver(), interrupt_before=["complete"],
        )
        monkeypatch.setattr(run_mod, "app", app)
        return run_mod, db

    return build


def _audit_rows(db: str, co_id: str) -> list[tuple]:
    conn = sqlite3.connect(db)
    try:
        return conn.execute(
            "SELECT pipeline_status, error_message FROM audit_log WHERE co_id = ? ORDER BY id",
            (co_id,),
        ).fetchall()
    finally:
        conn.close()


def test_paused_co_shows_awaiting_review_then_completes(offline_app):
    from change_order_agent.state.change_order_state import PipelineStatus
    run, _ = offline_app(confidence=0.9)

    paused = run.process_change_order(_state("CO-FLOW-001"))
    assert paused.pipeline.status == PipelineStatus.AWAITING_REVIEW
    assert paused.pipeline.awaiting_approval is True
    assert paused.routing.routing_executed is True
    assert paused.audit.audit_logged is True

    done = run.approve_and_complete("CO-FLOW-001")
    assert done.pipeline.status == PipelineStatus.COMPLETE
    assert done.pipeline.awaiting_approval is False
    assert done.pipeline.approved_at is not None


def test_rejected_co_is_halted_and_cannot_then_be_approved(offline_app):
    from change_order_agent.state.change_order_state import PipelineStatus
    run, _ = offline_app(confidence=0.9)

    run.process_change_order(_state("CO-FLOW-002"))
    rejected = run.reject_and_halt("CO-FLOW-002", "wrong clause cited")

    assert rejected.pipeline.status == PipelineStatus.HALTED
    assert rejected.pipeline.awaiting_approval is False
    assert "wrong clause cited" in rejected.pipeline.error_message
    assert run.app.get_state(config=run._config("CO-FLOW-002")).next == ()  # thread is finished

    # A stray approval afterwards must not flip the rejection to COMPLETE.
    after = run.approve_and_complete("CO-FLOW-002")
    assert after.pipeline.status == PipelineStatus.HALTED


def test_co_halted_at_the_gate_still_gets_an_audit_row(offline_app):
    from change_order_agent.state.change_order_state import PipelineStatus
    run, db = offline_app(confidence=0.30)  # LOW tier — the gate halts

    halted = run.process_change_order(_state("CO-FLOW-003"))

    assert halted.pipeline.status == PipelineStatus.HALTED
    assert "low scope confidence (30%)" in halted.pipeline.error_message
    assert halted.routing.routing_executed is False   # never routed
    assert halted.audit.audit_logged is True

    rows = _audit_rows(db, "CO-FLOW-003")
    assert len(rows) == 1
    assert rows[0][0] == "HALTED"
    assert "low scope confidence" in rows[0][1]
