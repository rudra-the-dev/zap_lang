from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .runtime import ZapError

MODEL_DIRECTIVE_RE = re.compile(r"^\s*ask\s+model\s+set\s+([A-Za-z0-9._:/-]+)\s*$")
DEFAULT_MODELS_DIR = Path(os.environ.get("ZAP_MODELS_DIR", "./models"))


def extract_required_models(source_code: str) -> list[str]:
    models: list[str] = []
    in_raw_block = False
    brace_depth = 0

    for raw_line in source_code.splitlines():
        stripped = raw_line.strip()

        if not in_raw_block and (
            stripped.startswith("embed python") or stripped.startswith("html {")
        ):
            in_raw_block = True
            brace_depth = stripped.count("{") - stripped.count("}")
            if brace_depth <= 0:
                in_raw_block = False
            continue

        if in_raw_block:
            brace_depth += stripped.count("{") - stripped.count("}")
            if brace_depth <= 0:
                in_raw_block = False
            continue

        match = MODEL_DIRECTIVE_RE.match(raw_line)
        if match:
            name = match.group(1)
            if name not in models:
                models.append(name)

    return models


def _normalize_model_key(model_name: str) -> str:
    return model_name.replace(":", "_").replace("/", "_")


def _exists_in_local_dir(model_name: str, models_dir: Path) -> bool:
    if not models_dir.exists():
        return False
    safe_key = _normalize_model_key(model_name)
    candidates = [
        models_dir / safe_key,
        models_dir / f"{safe_key}.gguf",
        models_dir / f"{safe_key}.model",
        models_dir / model_name,
    ]
    return any(path.exists() for path in candidates)


def _exists_in_ollama(model_name: str) -> bool:
    if shutil.which("ollama") is None:
        return False
    try:
        output = subprocess.check_output(
            ["ollama", "list"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except (subprocess.SubprocessError, OSError):
        return False

    target = model_name.lower()
    target_with_latest = target if ":" in target else f"{target}:latest"

    for line in output.splitlines()[1:]:
        parts = line.split()
        if not parts:
            continue
        installed = parts[0].lower()
        if installed == target or installed == target_with_latest:
            return True
    return False


def _install_model(model_name: str, models_dir: Path) -> None:
    if shutil.which("ollama") is None:
        raise ZapError(
            f"Cannot install '{model_name}': Ollama CLI not found on PATH. "
            "Install Ollama from https://ollama.com and re-run."
        )

    print(f"[Zap] Installing model '{model_name}'...")
    try:
        subprocess.run(["ollama", "pull", model_name], check=True)
    except subprocess.CalledProcessError as exc:
        raise ZapError(f"Failed to install model '{model_name}' (exit code {exc.returncode}).") from exc

    models_dir.mkdir(parents=True, exist_ok=True)
    marker = models_dir / f"{_normalize_model_key(model_name)}.model"
    marker.write_text(f"model={model_name}\n", encoding="utf-8")
    print(f"[Zap] Model '{model_name}' installed successfully.")


def run_precheck(
    source_code: str,
    models_dir: Path = DEFAULT_MODELS_DIR,
    auto_yes: bool = False,
) -> list[str]:
    required_models = extract_required_models(source_code)
    if not required_models:
        return []

    for model_name in required_models:
        if _exists_in_local_dir(model_name, models_dir) or _exists_in_ollama(model_name):
            continue

        if auto_yes:
            choice = "y"
        else:
            try:
                choice = input(
                    f'No model of that name ("{model_name}") found in directory. '
                    "Should it be installed? [Y/N]: "
                ).strip().lower()
            except EOFError:
                choice = "n"

        if choice in ("y", "yes"):
            _install_model(model_name, models_dir)
        else:
            print(f"[Zap] Model '{model_name}' installation declined. Exiting.")
            sys.exit(1)

    return required_models
