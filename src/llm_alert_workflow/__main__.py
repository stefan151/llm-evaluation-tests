"""Send one alert to a model and print the reply."""

import argparse
import asyncio
import json
from pathlib import Path

from openai import OpenAIError

from llm_alert_workflow.prompts import PROMPTS
from llm_alert_workflow.provider import open_model_client, triage_alert
from llm_alert_workflow.rag import retrieve_grounding
from llm_alert_workflow.settings import load_model_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alert_file", type=Path, help="Path to a JSON alert")
    parser.add_argument("--api", choices=("chat", "responses"), default="chat")
    parser.add_argument("--prompt", choices=PROMPTS, default="candidate")
    args = parser.parse_args()

    try:
        alert = json.loads(args.alert_file.read_text(encoding="utf-8"))
        if not isinstance(alert, dict) or not {"check", "field", "scope", "rows"} <= alert.keys():
            raise ValueError("The file needs an alert with check, field, scope, and rows.")
        if "expected" in alert:
            raise ValueError("Keep the expected answer in the eval case file.")

        settings = load_model_settings()
        context = None
        if "dataset" in alert:
            context = asyncio.run(retrieve_grounding({"input": alert}))["input"]
        with open_model_client(settings) as client:
            reply = triage_alert(
                client, model=settings.model, alert=alert, api=args.api,
                prompt_name=args.prompt, context=context,
            )
    except (OSError, ValueError, RuntimeError, OpenAIError) as error:
        parser.error(str(error))
    print(reply)


if __name__ == "__main__":
    main()
