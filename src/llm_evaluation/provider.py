import json

from llm_evaluation.rag import grounded_prompt
from llm_evaluation.settings import ModelSettings


def open_model_client(settings: ModelSettings):
    from openai import OpenAI

    return OpenAI(api_key=settings.api_key, base_url=settings.base_url, timeout=90.0, max_retries=1)


def triage_alert(
    client, *, model: str, alert: dict, context: dict, api: str = "chat",
    prompt_name: str = "candidate", usage: dict[str, int] | None = None,
) -> str:
    full_table = "columns" in alert and alert.get("scope") == "complete"
    prompt = grounded_prompt(context, prompt_name, full_table=full_table)
    assess = {"chat": assess_chat_alert, "responses": assess_alert}[api]
    if "columns" in alert:
        # Full-table evaluations may need more time to return a reply.
        client = client.with_options(timeout=300.0)
    return assess(client, model=model, prompt=prompt, alert=alert, usage=usage)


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


def assess_alert(client, *, model: str, prompt: str, alert: dict, usage: dict[str, int] | None = None) -> str:
    """Send the alert itself and return the unparsed model output."""
    response = client.responses.create(
        model=model,
        instructions=prompt,
        input=_encode_alert(alert),
        store=False,
    )
    if usage is not None:
        usage.update(token_usage(response, chat=False))
    if response.status != "completed":
        raise RuntimeError(f"Responses API returned status {response.status!r}")
    return response.output_text


def assess_chat_alert(client, *, model: str, prompt: str, alert: dict, usage: dict[str, int] | None = None) -> str:
    """Send the same inputs to an OpenAI-compatible Chat Completions server."""
    # Allow more room for the cited row IDs when the alert contains more evidence.
    reply_token_limit = max(256, 192 + 6 * len(alert.get("rows", ())))
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": _encode_alert(alert)},
        ],
        temperature=0,
        max_tokens=reply_token_limit,
    )
    if usage is not None:
        usage.update(token_usage(completion, chat=True))
    if not completion.choices:
        raise RuntimeError("Chat Completions API returned no choices")
    choice = completion.choices[0]
    if choice.finish_reason != "stop":
        raise RuntimeError(f"Chat Completions API ended with {choice.finish_reason!r}")
    return choice.message.content or ""
