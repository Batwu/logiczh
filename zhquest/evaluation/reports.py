"""Reports keep raw precision. Nulls are rendered as blank CSV cells."""
import csv
from pathlib import Path

from zhquest.io import atomic_json

PAIR_FIELDS = ("pair_id", "query_a", "query_b", "contrast_type", "transition_count",
               "pmrr_at_10", "pmrr_at_50", "pmrr_at_1000",
               "coverage_at_10", "coverage_at_50", "coverage_at_1000",
               "positive_hit_at_50", "negative_hit_at_50", "route")


def write_csv(path, rows, *, fieldnames=None):
    if not rows and fieldnames is None:
        return
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    temp = path.with_name(path.name + ".partial")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_report(output, report, rows, pair_rows):
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_query.csv", rows)
    write_csv(output / "per_pair.csv", pair_rows, fieldnames=PAIR_FIELDS)
    for key in ("summary", "contrast", "diagnostics"):
        write_csv(output / f"{key}.csv", report[key])
    atomic_json(output / "report.json", report)
