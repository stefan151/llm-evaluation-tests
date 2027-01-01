import json

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAIError, RateLimitError

from llm_evaluation.rag import grounded_prompt
from llm_evaluation.settings import ModelSettings


class ModelRequestError(RuntimeError):
    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


def request_failure(error: OpenAIError | ModelRequestError) -> tuple[str, str]:
    """Keep provider error bodies out of reports. They can echo prompts or credentials."""
    if isinstance(error, ModelRequestError):
        return error.status, str(error)
    if isinstance(error, APITimeoutError):
        return "timeout", "The model request timed out."
    if isinstance(error, APIConnectionError):
        return "unavailable", "Could not connect to the model endpoint."
    if isinstance(error, RateLimitError):
        return "rate_limit", "The provider rate limit was reached."
    if isinstance(error, APIStatusError):
        return "provider_error", f"The model provider returned HTTP {error.status_code}."
    return "provider_error", "The model request failed."


def check_context(settings: ModelSettings, content: str, output_tokens: int) -> None:
    """Use UTF-8 bytes plus framing headroom when an endpoint has a context limit."""
    if settings.context_tokens is None:
        return
    estimated_input = len(content.encode("utf-8")) + 96
    if estimated_input + output_tokens > settings.context_tokens:
        raise ModelRequestError(
            "oversized_input",
            f"Estimated input {estimated_input} plus output reserve {output_tokens} exceeds "
            f"the configured context limit {settings.context_tokens}.",
        )


def open_model_client(settings: ModelSettings):
    from openai import OpenAI

    return OpenAI(api_key=settings.api_key, base_url=settings.base_url, timeout=90.0, max_retries=1)


def prompt_for_alert(context: dict, alert: dict, variant: str) -> str:
    full_table = "columns" in alert and alert.get("scope") == "complete"
    return grounded_prompt(context, variant, full_table=full_table)


def triage_alert(
    client, *, model: str, alert: dict, context: dict, api: str = "chat",
    prompt_name: str = "candidate", usage: dict[str, int] | None = None,
    settings: ModelSettings | None = None,
) -> str:
    prompt = prompt_for_alert(context, alert, prompt_name)
    assess = {"chat": assess_chat_alert, "responses": assess_alert}[api]
    output_limit = None
    if settings is not None:
        reserve = settings.max_output_tokens or _default_output_tokens(alert)
        check_context(settings, prompt + _encode_alert(alert), reserve)
        if settings.max_output_tokens is not None or settings.context_tokens is not None:
            output_limit = reserve
    if "columns" in alert:
        # Full-table evaluations may need more time to return a reply.
        client = client.with_options(timeout=300.0)
    return assess(client, model=model, prompt=prompt, alert=alert, usage=usage, output_limit=output_limit)


def token_usage(reply, *, chat: bool) -> dict[str, int]:
    """Use the provider's counts when it reports both sides of the request."""
    usage = getattr(reply, "usage", None)
    input_tokens = getattr(usage, "prompt_tokens" if chat else "input_tokens", None)
    output_tokens = getattr(usage, "completion_tokens" if chat else "output_tokens", None)
    if isinstance(input_tokens, int) and isinstance(output_tokens, int):
        return {"input_tokens": input_tokens, "output_tokens": output_tokens}
    return {}


def _encode_alert(alert: dict) -> str:
    # Table alerts repeat many cells, so compact JSON leaves more room for the reply.
    separators = (",", ":") if "columns" in alert else None
    return json.dumps(alert, ensure_ascii=False, separators=separators)


def assess_alert(
    client, *, model: str, prompt: str, alert: dict, usage: dict[str, int] | None = None,
    output_limit: int | None = None,
) -> str:
    """Send the alert itself and return the unparsed model output."""
    options = {"max_output_tokens": output_limit} if output_limit is not None else {}
    response = client.responses.create(
        model=model,
        instructions=prompt,
        input=_encode_alert(alert),
        store=False,
        **options,
    )
    if usage is not None:
        usage.update(token_usage(response, chat=False))
    if response.status != "completed":
        raise ModelRequestError("incomplete_reply", f"Responses API returned status {response.status!r}")
    return response.output_text


def _default_output_tokens(alert: dict) -> int:
    return max(256, 192 + 6 * len(alert.get("rows", ())))


def assess_chat_alert(
    client, *, model: str, prompt: str, alert: dict, usage: dict[str, int] | None = None,
    output_limit: int | None = None,
) -> str:
    """Send the same inputs to an OpenAI-compatible Chat Completions server."""
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": _encode_alert(alert)},
        ],
        temperature=0,
        max_tokens=output_limit if output_limit is not None else _default_output_tokens(alert),
    )
    if usage is not None:
        usage.update(token_usage(completion, chat=True))
    if not completion.choices:
        raise ModelRequestError("incomplete_reply", "Chat Completions API returned no choices")
    choice = completion.choices[0]
    if choice.finish_reason != "stop":
        raise ModelRequestError("incomplete_reply", f"Chat Completions API ended with {choice.finish_reason!r}")
    return choice.message.content or ""
