import random


def sample_alert(check: str, field: str, rows: list[dict], affected: list[dict]) -> dict:
    """Keep the prompt small while showing examples of the actual issue."""
    visible = rows
    if len(rows) > 4:
        examples = affected[:2]
        if check == "duplicate" and affected:
            # Both rows need the same value for the duplicate to be visible.
            first_value = affected[0][field]
            examples = [row for row in affected if row[field] == first_value][:2]
        affected_ids = {row["record_id"] for row in affected}
        clean = [row for row in rows if row["record_id"] not in affected_ids]
        rng = random.Random(check)
        visible = examples + rng.sample(clean, min(2, len(clean)))
        rng.shuffle(visible)

    scope = "complete" if len(visible) == len(rows) else "excerpt"
    return {"check": check, "field": field, "scope": scope, "rows": visible}
