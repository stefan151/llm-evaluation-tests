import os
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation


SETTING_NAMES = ("AI_BASE_URL", "AI_MODEL", "AI_API_KEY")
DEFAULT_BASE_URL = "https://api.openai.com/v1"


@dataclass(frozen=True)
class ModelSettings:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    input_price: Decimal | None = None
    output_price: Decimal | None = None
    context_tokens: int | None = None
    max_output_tokens: int | None = None


def _price(name: str) -> Decimal | None:
    value = os.getenv(name, "").strip()
    if not value:
        return None
    try:
        price = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} must be a nonnegative USD price per million tokens.") from None
    if not price.is_finite() or price < 0:
        raise ValueError(f"{name} must be a nonnegative USD price per million tokens.")
    return price


def _token_limit(name: str) -> int | None:
    value = os.getenv(name, "").strip()
    if not value:
        return None
    if not value.isascii() or not value.isdecimal() or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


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
        input_price=_price("AI_INPUT_USD_PER_MILLION"),
        output_price=_price("AI_OUTPUT_USD_PER_MILLION"),
        context_tokens=_token_limit("AI_CONTEXT_TOKENS"),
        max_output_tokens=_token_limit("AI_MAX_OUTPUT_TOKENS"),
    )
