from __future__ import annotations

from ollama_smart_router.router import RouterConfig, choose_model, route_decision


def config() -> RouterConfig:
    return RouterConfig(
        ollama_base_url="http://ollama.test",
        models={
            "general": "general-model",
            "code": "code-model",
            "rag": "rag-model",
        },
        code_keywords=["write a", "create a"],
        rag_keywords=["uploaded file"],
    )


def test_manual_general_overrides_weighted_rag_signals() -> None:
    decision = route_decision(
        [{"role": "user", "content": "[general] summarize this PDF"}],
        config(),
    )

    assert decision.route == "general"
    assert decision.model == "general-model"
    assert decision.reason == "manual_general"


def test_rag_beats_generic_write_keyword_for_document_work() -> None:
    decision = route_decision(
        [{"role": "user", "content": "Write a report summarizing this PDF"}],
        config(),
    )

    assert decision.route == "rag"
    assert decision.model == "rag-model"
    assert decision.scores["rag"] > decision.scores["code"]


def test_recent_user_context_keeps_followups_on_code_model() -> None:
    decision = route_decision(
        [
            {"role": "user", "content": "Write a Python script to parse logs."},
            {"role": "assistant", "content": "Sure."},
            {"role": "user", "content": "Continue with the next part."},
        ],
        config(),
    )

    assert decision.route == "code"
    assert decision.model == "code-model"
    assert any(match.startswith("context:python") for match in decision.matches["code"])


def test_keyword_matching_uses_word_boundaries() -> None:
    cfg = config()
    cfg.code_keywords = ["go"]

    decision = route_decision(
        [{"role": "user", "content": "Summarize this ongoing policy document."}],
        cfg,
    )

    assert decision.route == "rag"
    assert decision.scores["code"] == 0


def test_choose_model_keeps_existing_tuple_api() -> None:
    model, reason = choose_model(
        [{"role": "user", "content": "Debug this Python traceback."}],
        config(),
    )

    assert model == "code-model"
    assert reason == "weighted_code"
