"""Utilities for saving and loading script-level model packages.

Each saved package mirrors the directory structure of ``scripts/`` inside
``models/`` at the repository root and uses a Faker-generated suffix
(``<script>-<random-name>.pt``) so runs never overwrite previous checkpoints.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from faker import Faker
import torch


_FAKER = Faker()


def _find_repo_root(start: Path) -> Path:
    """Walk upward from ``start`` to find the repository root."""
    current = start.resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "scripts").is_dir() and (candidate / "src").is_dir():
            return candidate
    return Path.cwd().resolve()


def _resolve_package_dir(script_path: Path, models_root: Path | None = None) -> tuple[Path, str]:
    """Return ``(target_dir, relative_script_str)`` mirroring ``scripts/`` under ``models/``."""
    resolved = script_path.resolve()
    repo_root = _find_repo_root(resolved)
    root = Path(models_root).resolve() if models_root is not None else (repo_root / "models")
    scripts_dir = repo_root / "scripts"

    try:
        rel_script = resolved.relative_to(scripts_dir)
        target_dir = root / rel_script.parent
        rel_script_str = str(Path("scripts") / rel_script)
    except ValueError:
        target_dir = root
        try:
            rel_script_str = str(resolved.relative_to(repo_root))
        except ValueError:
            rel_script_str = resolved.name

    return target_dir, rel_script_str


def _cpu_state_dict(module: torch.nn.Module) -> dict[str, Any]:
    return {
        k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
        for k, v in module.state_dict().items()
    }


def save_model_package(
    script_path: str | Path,
    problem: str,
    modules: Mapping[str, torch.nn.Module],
    *,
    config: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    models_root: str | Path | None = None,
    name: str | None = None,
) -> Path:
    """Save a bundle of trained ``nn.Module`` state dicts for a script.

    Parameters
    ----------
    script_path:
        Path to the calling script (typically ``__file__``). Its path under
        ``scripts/`` is mirrored under ``models/``.
    problem:
        Name of the problem the models were trained on.
    modules:
        Mapping of module names to ``torch.nn.Module`` instances.
    config:
        Optional dictionary of hyperparameters needed to reconstruct the modules.
    extra:
        Optional dictionary of additional metadata (e.g. training losses).
    models_root:
        Optional override for the root ``models/`` directory.
    name:
        Optional custom suffix instead of a Faker-generated slug.
    """
    script = Path(script_path)
    target_dir, rel_script = _resolve_package_dir(
        script,
        Path(models_root) if models_root is not None else None,
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    stem = script.stem
    if name is not None:
        run_name = name
        out_path = target_dir / f"{stem}-{run_name}.pt"
    else:
        while True:
            run_name = _FAKER.word()
            out_path = target_dir / f"{stem}-{run_name}.pt"
            if not out_path.exists():
                break

    package = {
        "problem": problem,
        "script": rel_script,
        "name": f"{stem}-{run_name}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": dict(config) if config is not None else {},
        "modules": {k: _cpu_state_dict(m) for k, m in modules.items()},
        "extra": dict(extra) if extra is not None else {},
    }
    torch.save(package, out_path)
    return out_path


def load_modules(
    package: Mapping[str, Any],
    modules: Mapping[str, torch.nn.Module],
    *,
    strict: bool = True,
) -> None:
    """Load saved state dicts from a loaded ``package`` into ``modules``."""
    saved_modules = package.get("modules", {})
    missing = [k for k in modules if k not in saved_modules]
    if missing:
        raise KeyError(
            f"Modules {missing} not found in package (available: {sorted(saved_modules.keys())})"
        )
    for key, module in modules.items():
        module.load_state_dict(saved_modules[key], strict=strict)


def resolve_model_package_path(
    script_path: str | Path,
    name: str | None = None,
    *,
    prefix: str | None = None,
    models_root: str | Path | None = None,
) -> Path:
    """Resolve a saved model package path by short ``name`` (or latest if ``None``).

    If ``name`` is a short run name (e.g. ``"skill-million"`` or ``"million"``),
    assumes ``<prefix>-<name>.pt`` inside the mirrored ``models/`` directory.
    Full file paths are also accepted if they exist.
    """
    script = Path(script_path)
    target_dir, _ = _resolve_package_dir(
        script,
        Path(models_root) if models_root is not None else None,
    )
    stem = prefix if prefix is not None else script.stem

    if name is None:
        candidates = sorted(
            target_dir.glob(f"{stem}-*.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError(
                f"No {stem}-*.pt checkpoints found in {target_dir}."
            )
        return candidates[0]

    direct = Path(name)
    if direct.is_file():
        return direct

    clean = name.removesuffix(".pt")
    if clean.startswith(f"{stem}-"):
        clean = clean[len(stem) + 1 :]
    candidate = target_dir / f"{stem}-{clean}.pt"
    if not candidate.exists():
        raise FileNotFoundError(f"Model package not found: {candidate}")
    return candidate


def load_model_package(
    path: str | Path,
    modules: Mapping[str, torch.nn.Module] | None = None,
    *,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    """Load a saved model package, optionally populating ``modules`` in place."""
    package = torch.load(Path(path), map_location=map_location, weights_only=False)
    if modules is not None:
        load_modules(package, modules, strict=strict)
    return package
