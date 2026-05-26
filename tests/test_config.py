from __future__ import annotations

from pathlib import Path

from ollama_smart_router.server import load_config


def test_load_config_merges_api_keys_from_file_and_environment(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
ollama_base_url: "http://ollama.test"
api_keys:
  - file-key
models:
  general: general-model
  code: code-model
  rag: rag-model
""".strip(),
        encoding="utf-8",
    )

    monkeypatch.setenv("OLLAMA_SMART_ROUTER_API_KEY", "env-key")
    monkeypatch.setenv("OLLAMA_SMART_ROUTER_API_KEYS", "extra-one,extra-two")

    config = load_config(config_path)

    assert config.api_keys == ["file-key", "env-key", "extra-one", "extra-two"]
    assert config.log_prompt_text is False
    assert config.expose_health_details is False
    assert config.readiness_check_models is True
