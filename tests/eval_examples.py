def inventory_example(dataset="runtime_inventory"):
    rule = {
        "id": "ITEM-COUNT-REQUIRED",
        "check": "missing",
        "field": "quantity",
        "title": "Item quantity is required",
        "text": "Flag rows with a null quantity.",
    }
    case = {
        "id": "missing-quantity",
        "alert": {
            "dataset": dataset,
            "check": "missing",
            "field": "quantity",
            "scope": "excerpt",
            "rows": [
                {"record_id": "test-item-01", "sku": "A", "quantity": None},
                {"record_id": "test-item-02", "sku": "B", "quantity": None},
                {"record_id": "test-item-03", "sku": "C", "quantity": 4},
            ],
        },
        "expected": {
            "severity": "high",
            "evidence_ids": ["test-item-01", "test-item-02"],
            "requirement_id": rule["id"],
        },
    }
    return case, rule
