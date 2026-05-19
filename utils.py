from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict
from urllib.request import urlretrieve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"


class ConfigManager:
    """Loads and serves nested config values from JSON."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        self.path = Path(config_path)
        self._config: Dict[str, Any] | None = None

    def load(self) -> Dict[str, Any]:
        if not self.path.exists():
            raise FileNotFoundError(f"Config file not found: {self.path}")
        with self.path.open("r", encoding="utf-8") as config_file:
            self._config = json.load(config_file)
        return self._config

    @property
    def data(self) -> Dict[str, Any]:
        if self._config is None:
            self.load()
        assert self._config is not None
        return self._config

    def get(self, dotted_key: str, default: Any = None) -> Any:
        current: Any = self.data
        for key in dotted_key.split("."):
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        return current


def resolve_project_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def setup_logger(
    name: str,
    log_file: str | Path,
    *,
    debug: bool = False,
    max_bytes: int = 2 * 1024 * 1024,
    backup_count: int = 3,
) -> logging.Logger:
    """Creates a rotating file logger and console logger."""

    resolved_log_file = resolve_project_path(log_file)
    resolved_log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG if debug else logging.INFO)
    logger.propagate = False

    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(threadName)s | %(name)s | %(message)s"
    )

    file_handler = RotatingFileHandler(
        resolved_log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG if debug else logging.INFO)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG if debug else logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def startup_banner() -> str:
    return (
        "\n"
        "===============================================================\n"
        " JARVIS MULTIMODAL ASSISTANT (VISION + VOICE + AI)\n"
        "===============================================================\n"
        " Controls:\n"
        "  - q / Esc: Quit\n"
        "  - d: Toggle debug mode\n"
        "  - v: Toggle voice mode manually\n"
        "---------------------------------------------------------------\n"
    )


def ensure_file_downloaded(target_path: str | Path, url: str, logger) -> Path:
    target = resolve_project_path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return target

    logger.info("Downloading model file from %s -> %s", url, target)
    urlretrieve(url, str(target))
    return target
