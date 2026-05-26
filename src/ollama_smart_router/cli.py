from __future__ import annotations

import argparse
import logging

import uvicorn

from .server import create_app, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Local smart model router for Ollama.")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML file.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind.")
    parser.add_argument("--port", default=8088, type=int, help="Port to bind.")
    parser.add_argument("--log-level", default="info", help="Log level.")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="[%(levelname)s] %(message)s",
    )

    config = load_config(args.config)
    if args.host in {"0.0.0.0", "::"} and not config.api_keys:
        logging.warning(
            "binding to %s without API keys configured; anyone who can reach this "
            "port can use your local Ollama backend",
            args.host,
        )

    app = create_app(config)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
