from __future__ import annotations

import logging
import sys
from pathlib import Path

from ollama_smart_router.cli import main


def test_cli_warns_when_public_bind_has_no_api_key(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
ollama_base_url: "http://ollama.test"
models:
  general: general-model
  code: code-model
  rag: rag-model
""".strip(),
        encoding="utf-8",
    )

    def fake_run(*args, **kwargs) -> None:
        return None

    monkeypatch.setattr(sys, "argv", ["ollama-smart-router", "--config", str(config_path), "--host", "0.0.0.0"])
    monkeypatch.setattr("ollama_smart_router.cli.uvicorn.run", fake_run)
    caplog.set_level(logging.WARNING)

    main()

    assert "binding to 0.0.0.0 without API keys configured" in caplog.text
