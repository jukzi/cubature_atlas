"""Standard-library validation for persistent Atlas search request ledgers."""
import json
import math
import re

REQUEST_FIELDS = {"degree", "max_points", "seconds", "seed", "status"}
RESULT_FIELDS = REQUEST_FIELDS | {"result"}
OPTIONAL_RESULT_FIELDS = {"run_id", "result_seconds"}
RULE_FILENAME = re.compile(r"CA-[A-Z0-9]+-[0-9]+-[0-9]+-[A-Z]+-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\.json")


def request_key(row):
    """One current request per degree; another attempt replaces that row."""
    return row["degree"]


def validate_ledger(rows):
    """Return unique degree rows, raising ValueError for invalid data."""
    if not isinstance(rows, list):
        raise ValueError("search ledger must contain a list of request objects")
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("search request must be an object")
        status = row.get("status")
        if status not in ("requested", "searched"):
            raise ValueError("search request status must be requested or searched")
        expected = REQUEST_FIELDS if status == "requested" else RESULT_FIELDS
        allowed = expected | OPTIONAL_RESULT_FIELDS if status == "searched" else expected
        if not expected <= set(row) <= allowed:
            raise ValueError("incorrect fields in " + status + " search request")
        for field in ("degree", "max_points", "seconds", "seed"):
            value = row[field]
            if type(value) is not int or value < (0 if field == "seed" else 1):
                raise ValueError("invalid integer search parameter: " + field)
        key = request_key(row)
        if key in seen:
            raise ValueError("duplicate search request degree: " + str(key))
        seen.add(key)
        if status == "searched":
            if "run_id" in row and (type(row["run_id"]) is not int or row["run_id"] <= 0):
                raise ValueError("invalid CI run_id")
            if "result_seconds" in row:
                elapsed = row["result_seconds"]
                if (type(elapsed) not in (int, float) or elapsed < 0 or
                        (type(elapsed) is float and not math.isfinite(elapsed))):
                    raise ValueError("invalid result_seconds")
            results = row["result"]
            if not isinstance(results, list):
                raise ValueError("search result must be a list of rule filenames")
            if any(not isinstance(name, str) or not RULE_FILENAME.fullmatch(name)
                   for name in results):
                raise ValueError("unsafe or noncanonical search result filename")
            if len(set(results)) != len(results):
                raise ValueError("duplicate search result filename")
    return rows


def _object_without_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field: " + key)
        result[key] = value
    return result


def parse_ledger(text: str):
    """Read one request object per nonempty line, with no wrapper."""
    if not isinstance(text, str):
        raise ValueError("search ledger must be UTF-8 text")
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line, object_pairs_hook=_object_without_duplicate_keys))
        except ValueError as err:
            raise ValueError(f"invalid search ledger line {number}: {err}") from err
    return validate_ledger(rows)


def dump_ledger(rows):
    """Write compact JSONL with one object per degree and a final newline."""
    return "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                   for row in validate_ledger(rows))
