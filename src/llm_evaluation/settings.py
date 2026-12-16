import os
from dataclasses import dataclass, field


SETTING_NAMES = ("AI_BASE_URL", "AI_MODEL", "AI_API_KEY")
DEFAULT_BASE_URL = "https://api.openai.com/v1"


@dataclass(frozen=True)
class ModelSettings:
    base_url: str
    model: str
    api_key: str = field(repr=False)


def load_model_settings() -> ModelSettings:
    """Select the endpoint and credentials together from a single source."""
    values: dict[str, str | None] = {name: os.environ[name] for name in SETTING_NAMES if name in os.environ}
    if not values:
        values = {name: os.getenv(name.replace("AI_", "OPENAI_", 1)) for name in SETTING_NAMES}

    settings = {name: (values.get(name) or "").strip() for name in SETTING_NAMES}
    missing = [name for name in ("AI_MODEL", "AI_API_KEY") if not settings[name]]
    if missing:
        raise ValueError(f"Set {', '.join(missing)} in your environment before calling the model.")

    return ModelSettings(
        base_url=settings["AI_BASE_URL"] or DEFAULT_BASE_URL,
        model=settings["AI_MODEL"],
        api_key=settings["AI_API_KEY"],
    )
