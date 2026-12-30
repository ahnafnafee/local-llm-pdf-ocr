"""Model input/output conventions, independent of inference transports."""

from dataclasses import dataclass, fields
from functools import lru_cache
import json
import os
from pathlib import Path
import re


@dataclass(frozen=True)
class ModelProfile:
    name: str = "generic"
    image_first: bool = False
    page_prompt: str | None = None
    crop_prompt: str | None = None
    grounding_prompt: str | None = None
    grounding_format: str = "json"
    temperature: float = 0.0
    grounded_temperature: float = 0.0
    grounded_retry_temperature: float | None = None
    native_layout: bool = False
    verify_inline_identifiers: bool = False
    max_image_dim: int = 1024
    source_image_dim: int | None = None
    source_dpi: int | None = None
    sampling: tuple[tuple[str, float], ...] = ()
    grounded_sampling: tuple[tuple[str, float], ...] = ()
    grounded_max_tokens: int = 4096
    crop_canvas_size: int | None = None
    crop_padding: float = 0.005
    crop_min_dim: int = 256
    # Rewrite inline LaTeX in transcriptions as Unicode text; a text layer holds what a reader types.
    latex_to_text: bool = True
    # Drop HTML formatting tags (tables, <br>) that models use for layout.
    html_to_text: bool = True
    # Hybrid LLM limits; None keeps OCRProcessor's defaults.
    page_timeout_s: float | None = None
    page_max_tokens: int | None = None
    crop_timeout_s: float | None = None
    crop_max_tokens: int | None = None


_BUILTIN_FILE = Path(__file__).with_name("model_profiles.json")
_FIELDS = {f.name for f in fields(ModelProfile)} - {"name"}


def _load_table(path: Path) -> dict[str, tuple[ModelProfile, re.Pattern | None]]:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"Cannot read model profiles from {path}: {e}") from e
    table = {}
    for name, spec in raw.items():
        if name.startswith("_"):
            continue
        spec = {k: v for k, v in spec.items() if not k.startswith("_")}
        match = spec.pop("match", None)
        unknown = spec.keys() - _FIELDS
        if unknown:
            raise ValueError(f"{path}: profile {name!r} has unknown fields {sorted(unknown)}")
        for key in ("sampling", "grounded_sampling"):
            if key in spec:
                spec[key] = tuple(spec[key].items())
        table[name] = (ModelProfile(name=name, **spec),
                       re.compile(match, re.IGNORECASE) if match else None)
    return table


@lru_cache(maxsize=None)
def _profiles(user_file: str | None) -> dict[str, tuple[ModelProfile, re.Pattern | None]]:
    """User entries (LLM_MODEL_PROFILES_FILE) override and match before built-ins."""
    table = _load_table(_BUILTIN_FILE)
    if not user_file:
        return table
    user = _load_table(Path(user_file))
    return {**user, **{k: v for k, v in table.items() if k not in user}}


def strip_end_token(text: str, profile: ModelProfile) -> str:
    """Remove the end marker that servers emit when they preserve special tokens."""
    if profile.grounding_format == "paddle" and text:
        return text.rstrip().removesuffix("</s>")
    return text


def _active() -> dict[str, tuple[ModelProfile, re.Pattern | None]]:
    return _profiles(os.getenv("LLM_MODEL_PROFILES_FILE") or None)


def profile_names() -> tuple[str, ...]:
    return tuple(_active())


def resolve_profile(model: str, profile: str | None = None) -> ModelProfile:
    """Resolve known model conventions; explicit names support server aliases.

    Unknown models keep the general transcription/JSON prompts. A profile
    changes prompts and decoding conventions, never endpoint or model identity.
    """
    table = _active()
    profile = profile if profile is not None else os.getenv("LLM_MODEL_PROFILE")
    if profile in (None, "", "auto"):
        profile = next((name for name, (_p, match) in table.items()
                        if match is not None and match.search(model)), "generic")
    if profile not in table:
        raise ValueError(f"Unknown model profile {profile!r}; choose {', '.join(table)}")
    return table[profile][0]
