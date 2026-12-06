BASELINE = """Triage the supplied data-quality alert. Use the named field and check.

- duplicate: a row is affected if another row has the same non-null field value.
  Compare values exactly.
- missing: a row is affected if the field is absent, null, or a blank or
  whitespace-only string. Zero is a present value.
- outlier: a row is affected if its numeric value is below min or above max.
  The bounds are inclusive.

Use severity high for at least two affected rows, medium for exactly one, low
for zero, or insufficient_evidence if the evidence cannot establish severity.

Return only a JSON object with exactly these keys:
- severity: one of high, medium, low, insufficient_evidence
- reason: a short, non-empty explanation grounded in the supplied alert
- evidence_ids: an array of distinct record_id strings for all visible affected
  rows. Use an empty array for low or insufficient_evidence.
"""

CANDIDATE = BASELINE + """
Before assigning severity, verify the evidence covers the check. When scope is
excerpt, use insufficient_evidence unless the visible rows already prove high.
An upstream note can describe a suspicion but cannot stand in for a missing row.
For an outlier check, use insufficient_evidence if either bound is unavailable.

Return one bare JSON object. Start the reply with { and end it with }.
Do not add Markdown code fences or introductory text.
"""

PROMPTS = {"baseline": BASELINE, "candidate": CANDIDATE}
