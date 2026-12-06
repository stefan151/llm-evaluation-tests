import json

from llm_alert_workflow.prompts import PROMPTS
from llm_alert_workflow.rag import grounded_prompt
from llm_alert_workflow.settings import ModelSettings


def open_model_client(settings: ModelSettings):
    from openai import OpenAI

    return OpenAI(api_key=settings.api_key, base_url=settings.base_url, timeout=90.0, max_retries=1)


def triage_alert(
    client, *, model: str, alert: dict, api: str = "chat",
    prompt_name: str = "candidate", context: dict | None = None,
) -> str:
    prompt = grounded_prompt(context, prompt_name) if context else PROMPTS[prompt_name]
    assess = {"chat": assess_chat_alert, "responses": assess_alert}[api]
    return assess(client, model=model, prompt=prompt, alert=alert)


def assess_alert(client, *, model: str, prompt: str, alert: dict) -> str:
    """Send the alert itself and return the unparsed model output."""
    response = client.responses.create(
        model=model,
        instructions=prompt,
        input=json.dumps(alert, ensure_ascii=False),
        store=False,
    )
    if response.status != "completed":
        raise RuntimeError(f"Responses API returned status {response.status!r}")
    return response.output_text


def assess_chat_alert(client, *, model: str, prompt: str, alert: dict) -> str:
    """Send the same inputs to an OpenAI-compatible Chat Completions server."""
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(alert, ensure_ascii=False)},
        ],
        temperature=0,
        max_tokens=256,
    )
    if not completion.choices:
        raise RuntimeError("Chat Completions API returned no choices")
    choice = completion.choices[0]
    if choice.finish_reason != "stop":
        raise RuntimeError(f"Chat Completions API ended with {choice.finish_reason!r}")
    return choice.message.content or ""
