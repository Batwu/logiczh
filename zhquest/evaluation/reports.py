"""Reports keep raw precision. Nulls are rendered as blank CSV cells."""
import csv
from pathlib import Path

from zhquest.io import atomic_json


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    temp = path.with_name(path.name + ".partial")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_report(output, report, rows):
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_query.csv", rows)
    for key in ("summary", "contrast", "diagnostics"):
        write_csv(output / f"{key}.csv", report[key])
    atomic_json(output / "report.json", report)
