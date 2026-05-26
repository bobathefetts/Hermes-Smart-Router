from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx

from ollama_smart_router.router import RouterConfig
from ollama_smart_router.server import create_app


def config(**overrides: Any) -> RouterConfig:
    values = {
        "ollama_base_url": "http://ollama.test",
        "models": {
            "general": "general-model",
            "code": "code-model",
            "rag": "rag-model",
        },
        "code_keywords": ["python"],
        "rag_keywords": ["pdf"],
        "unload_previous_model": True,
        "request_keep_alive": "0",
        "unload_cooldown_seconds": 0,
    }
    values.update(overrides)
    return RouterConfig(
        **values,
    )


@asynccontextmanager
async def router_client(
    ollama_transport: httpx.AsyncBaseTransport,
    router_config: RouterConfig | None = None,
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(router_config or config(), ollama_transport=ollama_transport)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://router.test"
        ) as client:
            yield client


class AsyncChunks(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


async def test_invalid_json_returns_openai_style_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("invalid requests should not reach Ollama")

    async with router_client(httpx.MockTransport(handler)) as client:
        response = await client.post(
            "/v1/chat/completions",
            content="{bad json",
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 400
    assert response.json()["error"] == {
        "message": "Invalid JSON in request body.",
        "type": "invalid_request_error",
        "param": "body",
        "code": "invalid_json",
    }


async def test_api_key_required_when_configured() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("unauthorized requests should not reach Ollama")

    async with router_client(
        httpx.MockTransport(handler),
        router_config=config(api_keys=["secret"]),
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hello"}]},
        )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json()["error"]["type"] == "authentication_error"


async def test_api_key_allows_openai_compatible_bearer_auth() -> None:
    seen_payloads: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"choices": []})

    async with router_client(
        httpx.MockTransport(handler),
        router_config=config(api_keys=["secret"]),
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret"},
            json={"messages": [{"role": "user", "content": "hello"}]},
        )

    assert response.status_code == 200
    assert seen_payloads[0]["model"] == "general-model"


async def test_missing_messages_returns_openai_style_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("invalid requests should not reach Ollama")

    async with router_client(httpx.MockTransport(handler)) as client:
        response = await client.post("/v1/chat/completions", json={"model": "front"})

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "messages"
    assert response.json()["error"]["code"] == "missing_required_parameter"


async def test_non_streaming_request_forwards_selected_model() -> None:
    seen_payloads: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [],
            },
        )

    async with router_client(httpx.MockTransport(handler)) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama-smart-router",
                "messages": [{"role": "user", "content": "Debug this Python error."}],
            },
        )

    assert response.status_code == 200
    assert seen_payloads[0]["model"] == "code-model"
    assert seen_payloads[0]["keep_alive"] == "0"


async def test_upstream_timeout_returns_openai_style_server_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    async with router_client(httpx.MockTransport(handler)) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hello"}]},
        )

    assert response.status_code == 504
    assert response.json()["error"]["type"] == "server_error"
    assert response.json()["error"]["code"] == "upstream_timeout"


async def test_streaming_response_closes_upstream_and_clears_active_model() -> None:
    stream = AsyncChunks([b"data: one\n\n", b"data: [DONE]\n\n"])

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
        )

    async with router_client(
        httpx.MockTransport(handler),
        router_config=config(expose_health_details=True),
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "stream": True,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        health = await client.get("/health")

    assert response.status_code == 200
    assert response.text == "data: one\n\ndata: [DONE]\n\n"
    assert stream.closed is True
    assert health.json()["active_models"] == {}


async def test_health_hides_details_by_default() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": []})

    async with router_client(httpx.MockTransport(handler)) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_readiness_checks_ollama_and_required_models() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "general-model"},
                    {"name": "code-model"},
                    {"name": "rag-model"},
                ]
            },
        )

    async with router_client(httpx.MockTransport(handler)) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_readiness_reports_missing_models() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": "general-model"}]})

    async with router_client(
        httpx.MockTransport(handler),
        router_config=config(expose_health_details=True),
    ) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "degraded"
    assert response.json()["missing_models"] == ["code-model", "rag-model"]


async def test_readiness_hides_missing_model_names_by_default() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": "general-model"}]})

    async with router_client(httpx.MockTransport(handler)) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "reason": "missing",
        "missing_model_count": 2,
    }


async def test_prompt_text_not_logged_by_default(caplog) -> None:
    secret_prompt = "my private prompt contains SECRET-123"

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    caplog.set_level(logging.INFO, logger="ollama-smart-router")
    async with router_client(httpx.MockTransport(handler)) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": secret_prompt}]},
        )

    assert response.status_code == 200
    assert "SECRET-123" not in caplog.text
    assert "prompt_logging=disabled" in caplog.text


async def test_model_switch_schedules_previous_model_unload() -> None:
    unload_payloads: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            unload_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"done": True})

        return httpx.Response(200, json={"choices": []})

    async with router_client(httpx.MockTransport(handler)) as client:
        await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Debug Python."}]},
        )
        await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Summarize this PDF."}]},
        )
        await asyncio.sleep(0.05)

    assert unload_payloads == [
        {"model": "code-model", "prompt": "", "keep_alive": 0}
    ]
