#!/usr/bin/env python3
"""Extract machine-readable host-profile records from a simulator log."""

import argparse
import json
import sys
from pathlib import Path


PREFIX = "VULKAN_SIM_HOST_PROFILE "


def parse_value(value):
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def parse_records(lines):
    records = []
    for line_number, line in enumerate(lines, 1):
        marker = line.find(PREFIX)
        if marker < 0:
            continue
        fields = {"line": line_number}
        for token in line[marker + len(PREFIX) :].strip().split():
            if "=" not in token:
                continue
            key, value = token.split("=", 1)
            fields[key] = parse_value(value)
        records.append(fields)
    return records


def group_reports(records):
    reports = []
    current = None
    for record in records:
        if record.get("kind") == "summary":
            current = {"summary": record, "records": []}
            reports.append(current)
        if current is None:
            current = {"summary": None, "records": []}
            reports.append(current)
        current["records"].append(record)
    return reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", help="simulator log; stdin if omitted")
    parser.add_argument("-o", "--output", help="JSON output; stdout if omitted")
    args = parser.parse_args()

    if args.input:
        source = Path(args.input)
        with source.open("r", encoding="utf-8", errors="replace") as stream:
            records = parse_records(stream)
        source_name = str(source)
    else:
        records = parse_records(sys.stdin)
        source_name = "stdin"

    document = {
        "schema": "vulkan_sim_host_profile_v1",
        "source": source_name,
        "report_count": sum(record.get("kind") == "summary" for record in records),
        "record_count": len(records),
        "reports": group_reports(records),
    }
    serialized = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(serialized, encoding="utf-8")
    else:
        sys.stdout.write(serialized)


if __name__ == "__main__":
    main()
