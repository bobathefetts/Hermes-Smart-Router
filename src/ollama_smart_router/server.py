from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Awaitable

import httpx
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.responses import Response

from .router import RouterConfig, latest_user_text, route_decision

log = logging.getLogger("ollama-smart-router")

AUTH_EXEMPT_PATHS = {"/health", "/health/live", "/health/ready"}


def _bool_config(raw: dict[str, Any], key: str, default: bool) -> bool:
    value = raw.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _float_config(raw: dict[str, Any], key: str, default: float) -> float:
    return float(raw.get(key, default))


def _optional_float_config(
    raw: dict[str, Any], key: str, default: float | None
) -> float | None:
    value = raw.get(key, default)
    if value is None:
        return None
    return float(value)


def _int_config(raw: dict[str, Any], key: str, default: int) -> int:
    return int(raw.get(key, default))


def _weight_map(raw: Any) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    return {str(keyword): float(weight) for keyword, weight in raw.items()}


def _string_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [item.strip() for item in raw.split(",") if item.strip()]
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    return [str(raw).strip()] if str(raw).strip() else []


def _configured_api_keys(raw: dict[str, Any]) -> list[str]:
    keys = _string_list(raw.get("api_keys"))
    keys.extend(_string_list(os.getenv("OLLAMA_SMART_ROUTER_API_KEY")))
    keys.extend(_string_list(os.getenv("OLLAMA_SMART_ROUTER_API_KEYS")))
    return list(dict.fromkeys(keys))


def load_config(path: str | Path) -> RouterConfig:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    routing = raw.get("routing", {})
    models = raw.get("models", {})

    required = ["general", "code", "rag"]
    missing = [key for key in required if key not in models]
    if missing:
        raise ValueError(f"Missing required model mapping(s): {', '.join(missing)}")

    return RouterConfig(
        ollama_base_url=str(raw.get("ollama_base_url", "http://localhost:11434")).rstrip("/"),
        models=models,
        code_keywords=list(routing.get("code_keywords", [])),
        rag_keywords=list(routing.get("rag_keywords", [])),
        unload_previous_model=_bool_config(raw, "unload_previous_model", True),
        request_keep_alive=raw.get("request_keep_alive", "0"),
        ollama_timeout_connect=_float_config(raw, "ollama_timeout_connect", 10.0),
        ollama_timeout_read=_optional_float_config(raw, "ollama_timeout_read", 300.0),
        ollama_timeout_write=_float_config(raw, "ollama_timeout_write", 10.0),
        ollama_timeout_pool=_float_config(raw, "ollama_timeout_pool", 10.0),
        unload_request_timeout=_float_config(raw, "unload_request_timeout", 10.0),
        unload_cooldown_seconds=_float_config(raw, "unload_cooldown_seconds", 2.0),
        code_weights=_weight_map(routing.get("code_weights", {})),
        rag_weights=_weight_map(routing.get("rag_weights", {})),
        routing_context_messages=_int_config(raw, "routing_context_messages", 6),
        routing_score_threshold=_float_config(raw, "routing_score_threshold", 1.0),
        api_keys=_configured_api_keys(raw),
        log_prompt_text=_bool_config(raw, "log_prompt_text", False),
        expose_health_details=_bool_config(raw, "expose_health_details", False),
        readiness_check_models=_bool_config(raw, "readiness_check_models", True),
    )


class ModelLifecycle:
    def __init__(self, config: RouterConfig, client: httpx.AsyncClient) -> None:
        self._config = config
        self._client = client
        self._lock = asyncio.Lock()
        self._active_counts: dict[str, int] = {}
        self._last_model: str | None = None
        self._pending_unloads: dict[str, asyncio.Task[None]] = {}

    async def begin_request(self, model: str) -> None:
        async with self._lock:
            pending_unload = self._pending_unloads.pop(model, None)
            if pending_unload:
                pending_unload.cancel()

            previous_model = self._last_model
            self._last_model = model
            self._active_counts[model] = self._active_counts.get(model, 0) + 1

            if (
                self._config.unload_previous_model
                and previous_model
                and previous_model != model
            ):
                self._schedule_unload_locked(previous_model)

    async def end_request(self, model: str) -> None:
        async with self._lock:
            active_count = self._active_counts.get(model, 0)
            if active_count <= 1:
                self._active_counts.pop(model, None)
            else:
                self._active_counts[model] = active_count - 1

            if self._config.unload_previous_model and model != self._last_model:
                self._schedule_unload_locked(model)

    async def snapshot(self) -> dict[str, Any]:
        async with self._lock:
            return {
                "last_model": self._last_model,
                "active_models": dict(self._active_counts),
                "pending_unloads": list(self._pending_unloads),
            }

    async def close(self) -> None:
        async with self._lock:
            pending_unloads = list(self._pending_unloads.values())
            self._pending_unloads.clear()

        for task in pending_unloads:
            task.cancel()
        if pending_unloads:
            await asyncio.gather(*pending_unloads, return_exceptions=True)

    def _schedule_unload_locked(self, model: str) -> None:
        if self._active_counts.get(model, 0) > 0:
            return
        if model == self._last_model:
            return
        if model in self._pending_unloads:
            return

        self._pending_unloads[model] = asyncio.create_task(
            self._unload_after_cooldown(model)
        )

    async def _unload_after_cooldown(self, model: str) -> None:
        try:
            cooldown = max(0.0, self._config.unload_cooldown_seconds)
            if cooldown:
                await asyncio.sleep(cooldown)

            async with self._lock:
                if self._active_counts.get(model, 0) > 0 or model == self._last_model:
                    return

            await self._unload_model(model)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("could not unload model %s: %s", model, exc)
        finally:
            async with self._lock:
                if self._pending_unloads.get(model) is asyncio.current_task():
                    self._pending_unloads.pop(model, None)

    async def _unload_model(self, model: str) -> None:
        try:
            response = await self._client.post(
                f"{self._config.ollama_base_url}/api/generate",
                json={"model": model, "prompt": "", "keep_alive": 0},
                timeout=self._config.unload_request_timeout,
            )
        except httpx.RequestError as exc:
            log.warning("could not unload model %s: %s", model, exc)
            return

        if response.status_code >= 400:
            log.warning(
                "could not unload model %s: upstream status=%s body=%r",
                model,
                response.status_code,
                response.text[:300],
            )
            return

        log.info("unloaded previous model: %s", model)


def _ollama_timeout(config: RouterConfig) -> httpx.Timeout:
    return httpx.Timeout(
        connect=config.ollama_timeout_connect,
        read=config.ollama_timeout_read,
        write=config.ollama_timeout_write,
        pool=config.ollama_timeout_pool,
    )


def _openai_error_response(
    status_code: int,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    param: str | None = None,
    code: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        headers=headers,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": code,
            }
        },
    )


def _auth_error(message: str) -> JSONResponse:
    return _openai_error_response(
        401,
        message,
        error_type="authentication_error",
        code="unauthorized",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _upstream_error(status_code: int, message: str, code: str) -> JSONResponse:
    return _openai_error_response(
        status_code,
        message,
        error_type="server_error",
        code=code,
    )


def _extract_api_key(request: Request) -> str | None:
    authorization = request.headers.get("authorization", "").strip()
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()

    api_key = request.headers.get("x-api-key", "").strip()
    if api_key:
        return api_key

    return None


def _is_authorized(request: Request, config: RouterConfig) -> bool:
    if not config.api_keys:
        return True

    submitted_key = _extract_api_key(request)
    if not submitted_key:
        return False

    return any(secrets.compare_digest(submitted_key, key) for key in config.api_keys)


def _content_is_valid(content: Any) -> bool:
    if content is None or isinstance(content, str):
        return True
    if isinstance(content, list):
        return all(isinstance(part, (str, dict)) for part in content)
    return False


def _validate_chat_completion_body(body: Any) -> JSONResponse | None:
    if not isinstance(body, dict):
        return _openai_error_response(
            400,
            "Request body must be a JSON object.",
            param="body",
            code="invalid_type",
        )

    if "messages" not in body:
        return _openai_error_response(
            400,
            "Missing required parameter: messages.",
            param="messages",
            code="missing_required_parameter",
        )

    messages = body["messages"]
    if not isinstance(messages, list):
        return _openai_error_response(
            400,
            "messages must be an array.",
            param="messages",
            code="invalid_type",
        )

    if not messages:
        return _openai_error_response(
            400,
            "messages must contain at least one message.",
            param="messages",
            code="empty_messages",
        )

    for index, message in enumerate(messages):
        message_param = f"messages[{index}]"
        if not isinstance(message, dict):
            return _openai_error_response(
                400,
                f"{message_param} must be an object.",
                param=message_param,
                code="invalid_type",
            )

        role = message.get("role")
        if not isinstance(role, str) or not role:
            return _openai_error_response(
                400,
                f"{message_param}.role must be a non-empty string.",
                param=f"{message_param}.role",
                code="invalid_type",
            )

        if "content" in message and not _content_is_valid(message["content"]):
            return _openai_error_response(
                400,
                f"{message_param}.content must be a string, array, or null.",
                param=f"{message_param}.content",
                code="invalid_type",
            )

    if "stream" in body and not isinstance(body["stream"], bool):
        return _openai_error_response(
            400,
            "stream must be a boolean.",
            param="stream",
            code="invalid_type",
        )

    return None


async def _read_chat_completion_body(
    request: Request,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    try:
        body = await request.json()
    except json.JSONDecodeError:
        return None, _openai_error_response(
            400,
            "Invalid JSON in request body.",
            param="body",
            code="invalid_json",
        )
    except UnicodeDecodeError:
        return None, _openai_error_response(
            400,
            "Request body must be valid UTF-8 JSON.",
            param="body",
            code="invalid_encoding",
        )
    except ValueError:
        return None, _openai_error_response(
            400,
            "Invalid JSON in request body.",
            param="body",
            code="invalid_json",
        )

    validation_error = _validate_chat_completion_body(body)
    if validation_error:
        return None, validation_error

    return body, None


async def _stream_upstream_response(
    request: Request,
    lifecycle: ModelLifecycle,
    model: str,
    upstream: httpx.Response,
) -> AsyncIterator[bytes]:
    try:
        async for chunk in upstream.aiter_bytes():
            if await request.is_disconnected():
                break
            if chunk:
                yield chunk
    except asyncio.CancelledError:
        raise
    except httpx.RequestError as exc:
        log.warning("upstream Ollama stream failed for model %s: %s", model, exc)
    finally:
        await upstream.aclose()
        await lifecycle.end_request(model)


async def _health_payload(
    request: Request, config: RouterConfig, status: str = "ok"
) -> dict[str, Any]:
    payload: dict[str, Any] = {"status": status}
    if not config.expose_health_details:
        return payload

    lifecycle_state = await request.app.state.model_lifecycle.snapshot()
    return {
        **payload,
        "ollama_base_url": config.ollama_base_url,
        "models": config.models,
        "auth_enabled": bool(config.api_keys),
        **lifecycle_state,
    }


async def _ollama_readiness(
    client: httpx.AsyncClient, config: RouterConfig
) -> tuple[bool, dict[str, Any]]:
    try:
        response = await client.get(
            f"{config.ollama_base_url}/api/tags",
            timeout=config.ollama_timeout_connect,
        )
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        return False, {"ollama": "timeout", "error": str(exc)}
    except httpx.RequestError as exc:
        return False, {"ollama": "unreachable", "error": str(exc)}
    except httpx.HTTPStatusError as exc:
        return False, {
            "ollama": "error",
            "status_code": exc.response.status_code,
            "error": exc.response.text[:300],
        }

    payload: dict[str, Any] = {"ollama": "reachable"}
    if not config.readiness_check_models:
        return True, payload

    try:
        tags = response.json()
    except ValueError:
        return False, {"ollama": "invalid_response"}

    available_models = {
        str(model.get("name", ""))
        for model in tags.get("models", [])
        if isinstance(model, dict)
    }
    required_models = set(config.models.values())
    missing_models = sorted(required_models - available_models)
    if missing_models:
        payload["models"] = "missing"
        payload["missing_models"] = missing_models
        return False, payload

    payload["models"] = "available"
    return True, payload


def create_app(
    config: RouterConfig, ollama_transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client = httpx.AsyncClient(
            timeout=_ollama_timeout(config), transport=ollama_transport
        )
        lifecycle = ModelLifecycle(config, client)
        app.state.ollama_client = client
        app.state.model_lifecycle = lifecycle
        try:
            yield
        finally:
            await lifecycle.close()
            await client.aclose()

    app = FastAPI(title="Ollama Smart Router", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def require_api_key(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.url.path in AUTH_EXEMPT_PATHS or _is_authorized(request, config):
            return await call_next(request)

        return _auth_error("Invalid or missing API key.")

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        return await _health_payload(request, config)

    @app.get("/health/live")
    async def health_live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    async def health_ready(request: Request) -> JSONResponse:
        client: httpx.AsyncClient = request.app.state.ollama_client
        ready, details = await _ollama_readiness(client, config)
        status_code = 200 if ready else 503
        payload: dict[str, Any] = {"status": "ok" if ready else "degraded"}
        if config.expose_health_details:
            payload.update(details)
        elif not ready:
            payload["reason"] = details.get("models") or details.get(
                "ollama", "not_ready"
            )
            if "missing_models" in details:
                payload["missing_model_count"] = len(details["missing_models"])
        return JSONResponse(status_code=status_code, content=payload)

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        unique_models = list(dict.fromkeys(config.models.values()))
        return {
            "object": "list",
            "data": [
                {"id": model, "object": "model", "owned_by": "ollama-smart-router"}
                for model in unique_models
            ],
        }

    @app.get("/v1/models/{model_id:path}")
    def model_detail(model_id: str) -> dict[str, Any]:
        return {
            "id": model_id,
            "object": "model",
            "owned_by": "ollama-smart-router",
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body, request_error = await _read_chat_completion_body(request)
        if request_error:
            return request_error
        assert body is not None

        messages = body["messages"]

        decision = route_decision(messages, config)
        selected_model = decision.model
        user_text = latest_user_text(messages)

        body["model"] = selected_model
        if config.request_keep_alive is not None:
            body["keep_alive"] = config.request_keep_alive

        if config.log_prompt_text:
            log.info(
                "selected model=%s reason=%s scores=%s matches=%s latest_user_text=%r",
                selected_model,
                decision.reason,
                decision.scores,
                decision.matches,
                user_text[:300],
            )
        else:
            log.info(
                "selected model=%s reason=%s scores=%s matches=%s prompt_logging=disabled",
                selected_model,
                decision.reason,
                decision.scores,
                decision.matches,
            )

        client: httpx.AsyncClient = request.app.state.ollama_client
        lifecycle: ModelLifecycle = request.app.state.model_lifecycle
        ollama_url = f"{config.ollama_base_url}/v1/chat/completions"
        stream = bool(body.get("stream", False))

        await lifecycle.begin_request(selected_model)

        if stream:
            try:
                upstream_request = client.build_request("POST", ollama_url, json=body)
                upstream = await client.send(upstream_request, stream=True)
            except httpx.TimeoutException as exc:
                await lifecycle.end_request(selected_model)
                return _upstream_error(
                    504,
                    f"upstream Ollama request timed out: {exc}",
                    "upstream_timeout",
                )
            except httpx.RequestError as exc:
                await lifecycle.end_request(selected_model)
                return _upstream_error(
                    502,
                    f"upstream Ollama request failed: {exc}",
                    "upstream_request_failed",
                )

            if upstream.status_code >= 400:
                error_body = (await upstream.aread()).decode(
                    "utf-8", errors="replace"
                )
                await upstream.aclose()
                await lifecycle.end_request(selected_model)
                return _upstream_error(
                    upstream.status_code,
                    f"upstream Ollama returned status {upstream.status_code}: {error_body[:500]}",
                    "upstream_error",
                )

            return StreamingResponse(
                _stream_upstream_response(
                    request, lifecycle, selected_model, upstream
                ),
                media_type=upstream.headers.get("content-type", "text/event-stream"),
                status_code=upstream.status_code,
            )

        try:
            upstream = await client.post(ollama_url, json=body)
            try:
                upstream_body = upstream.json()
            except json.JSONDecodeError:
                if upstream.status_code >= 400:
                    return _upstream_error(
                        upstream.status_code,
                        f"upstream Ollama returned status {upstream.status_code}: {upstream.text[:500]}",
                        "upstream_error",
                    )
                return _upstream_error(
                    502,
                    "upstream Ollama returned non-JSON response",
                    "upstream_non_json",
                )
            return JSONResponse(content=upstream_body, status_code=upstream.status_code)
        except httpx.TimeoutException as exc:
            return _upstream_error(
                504, f"upstream Ollama request timed out: {exc}", "upstream_timeout"
            )
        except httpx.RequestError as exc:
            return _upstream_error(
                502,
                f"upstream Ollama request failed: {exc}",
                "upstream_request_failed",
            )
        finally:
            await lifecycle.end_request(selected_model)

    return app
