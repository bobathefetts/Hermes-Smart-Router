from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


DEFAULT_CODE_WEIGHTS = {
    "code": 1.5,
    "script": 2.5,
    "python": 2.5,
    "bash": 2.5,
    "powershell": 2.5,
    "javascript": 2.0,
    "typescript": 2.0,
    "docker": 2.0,
    "linux": 1.5,
    "terminal": 1.5,
    "command": 1.25,
    "error": 1.25,
    "traceback": 3.0,
    "stack trace": 3.0,
    "exception": 2.0,
    "debug": 2.0,
    "fix": 1.5,
    "function": 1.5,
    "class": 1.25,
    "api": 1.25,
    "json": 1.0,
    "yaml": 1.0,
    "systemctl": 2.5,
    "chmod": 2.5,
    "chown": 2.5,
    "nvidia-smi": 2.5,
    "write a script": 4.0,
    "write code": 4.0,
    "code review": 3.5,
    "review this code": 4.0,
    "review this file": 2.0,
    "unit test": 2.5,
}

DEFAULT_RAG_WEIGHTS = {
    "summarize": 3.0,
    "summary": 2.5,
    "document": 3.0,
    "documents": 3.0,
    "pdf": 4.0,
    "rag": 3.5,
    "white paper": 4.0,
    "whitepaper": 4.0,
    "analyze": 1.5,
    "review": 1.0,
    "technical analysis": 3.0,
    "compare": 2.0,
    "extract": 3.0,
    "policy": 3.0,
    "manual": 2.5,
    "requirements": 3.0,
    "report": 3.0,
    "uploaded file": 4.0,
    "knowledge base": 4.0,
    "article": 2.0,
    "paper": 2.5,
    "contract": 3.0,
    "transcript": 2.5,
}

MANUAL_ROUTE_PATTERNS = {
    "code": ("[code]", "use coding model", "use code model"),
    "rag": ("[rag]", "use rag model", "use document model"),
    "general": ("[general]", "use general model"),
}


@dataclass
class RouterConfig:
    ollama_base_url: str
    models: dict[str, str]
    code_keywords: list[str]
    rag_keywords: list[str]
    unload_previous_model: bool = True
    request_keep_alive: str | int | None = "0"
    ollama_timeout_connect: float = 10.0
    ollama_timeout_read: float | None = 300.0
    ollama_timeout_write: float = 10.0
    ollama_timeout_pool: float = 10.0
    unload_request_timeout: float = 10.0
    unload_cooldown_seconds: float = 2.0
    code_weights: dict[str, float] = field(default_factory=dict)
    rag_weights: dict[str, float] = field(default_factory=dict)
    routing_context_messages: int = 6
    routing_score_threshold: float = 1.0
    api_keys: list[str] = field(default_factory=list)
    log_prompt_text: bool = False
    expose_health_details: bool = False
    readiness_check_models: bool = True


@dataclass(frozen=True)
class RouteDecision:
    model: str
    route: str
    reason: str
    scores: dict[str, float]
    matches: dict[str, list[str]]


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(str(item["content"]))
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return " ".join(parts)
    return str(content)


def latest_user_text(messages: list[dict[str, Any]]) -> str:
    user_messages = [m for m in messages if m.get("role") == "user"]
    if not user_messages:
        return ""
    return _content_to_text(user_messages[-1].get("content", ""))


def _recent_context_text(messages: list[dict[str, Any]], limit: int) -> str:
    relevant_roles = {"system", "developer", "user", "tool"}
    relevant_messages = [
        m for m in messages[-max(1, limit) :] if m.get("role") in relevant_roles
    ]
    return "\n".join(_content_to_text(m.get("content", "")) for m in relevant_messages)


def _manual_route(text: str) -> str | None:
    lowered = text.lower()
    for route, patterns in MANUAL_ROUTE_PATTERNS.items():
        if any(pattern in lowered for pattern in patterns):
            return route
    return None


def _phrase_in_text(phrase: str, text: str) -> bool:
    phrase = phrase.strip().lower()
    if not phrase:
        return False

    escaped = re.escape(phrase)
    if re.search(r"\w", phrase):
        pattern = rf"(?<!\w){escaped}(?!\w)"
    else:
        pattern = escaped
    return re.search(pattern, text) is not None


def _merge_weights(
    defaults: dict[str, float],
    keywords: list[str],
    custom_weights: dict[str, float],
) -> dict[str, float]:
    merged = dict(defaults)
    for keyword in keywords:
        merged.setdefault(keyword, 1.0)
    for keyword, weight in custom_weights.items():
        merged[keyword] = float(weight)
    return merged


def _score_signals(
    latest_text: str,
    context_text: str,
    weights: dict[str, float],
) -> tuple[float, list[str]]:
    score = 0.0
    matches: list[str] = []

    for phrase, weight in weights.items():
        if _phrase_in_text(phrase, latest_text):
            weighted = weight * 2.0
            score += weighted
            matches.append(f"latest:{phrase}:{weighted:g}")
        elif _phrase_in_text(phrase, context_text):
            weighted = weight * 0.75
            score += weighted
            matches.append(f"context:{phrase}:{weighted:g}")

    return score, matches


def route_decision(messages: list[dict[str, Any]], config: RouterConfig) -> RouteDecision:
    latest_text = latest_user_text(messages).lower()
    context_text = _recent_context_text(
        messages, config.routing_context_messages
    ).lower()

    manual_route = _manual_route(latest_text)
    if manual_route:
        return RouteDecision(
            model=config.models[manual_route],
            route=manual_route,
            reason=f"manual_{manual_route}",
            scores={manual_route: float("inf")},
            matches={manual_route: ["manual_tag"]},
        )

    code_weights = _merge_weights(
        DEFAULT_CODE_WEIGHTS, config.code_keywords, config.code_weights
    )
    rag_weights = _merge_weights(
        DEFAULT_RAG_WEIGHTS, config.rag_keywords, config.rag_weights
    )

    code_score, code_matches = _score_signals(latest_text, context_text, code_weights)
    rag_score, rag_matches = _score_signals(latest_text, context_text, rag_weights)

    scores = {"code": code_score, "rag": rag_score, "general": 0.0}
    matches = {"code": code_matches, "rag": rag_matches, "general": []}

    best_route = "code" if code_score >= rag_score else "rag"
    best_score = scores[best_route]

    if best_score < config.routing_score_threshold:
        return RouteDecision(
            model=config.models["general"],
            route="general",
            reason="default_general",
            scores=scores,
            matches=matches,
        )

    return RouteDecision(
        model=config.models[best_route],
        route=best_route,
        reason=f"weighted_{best_route}",
        scores=scores,
        matches=matches,
    )


def choose_model(messages: list[dict[str, Any]], config: RouterConfig) -> tuple[str, str]:
    decision = route_decision(messages, config)
    return decision.model, decision.reason
