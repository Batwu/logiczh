"""Reports keep raw precision. Nulls are rendered as blank CSV cells."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from zhquest.io import atomic_json

PAIR_FIELDS = ("pair_id", "query_a", "query_b", "contrast_type", "transition_count",
               "pmrr_at_10", "pmrr_at_50", "pmrr_at_1000",
               "coverage_at_10", "coverage_at_50", "coverage_at_1000",
               "positive_hit_at_50", "negative_hit_at_50", "route")


def percentage_score(value):
    if value is None:
        return "—"
    rounded = Decimal(str(value)).scaleb(2).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return format(rounded if rounded else abs(rounded), ".2f")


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


def write_comparison(path, rows):
    """Display the paper's tables using the same unrounded rows as comparison.csv."""
    groups = {}
    for row in rows:
        key = (row["mode"], row["query_ids_sha256"], row["pair_ids_sha256"], row["candidate_sha256"])
        groups.setdefault(key, []).append(row)

    lines = ["# C-SCIR 实验对比", "",
             "指标乘以 100，保留两位小数。— 表示不适用。点击运行编号查看逐题结果。"
             "完整精度及输入来源见 [comparison.csv](comparison.csv)。", ""]
    tables = [
        ("主实验", ("nDCG@10", "nDCG@50", "Recall@10", "Recall@50", "PairAcc@50"),
         ("ndcg_at_10", "ndcg_at_50", "recall_at_10", "recall_at_50", "pair_acc_at_50")),
        ("组合逻辑理解", ("pMRR@10", "pMRR@50", "Coverage@10", "Coverage@50", "Positive Hit@50 ↑", "Negative Hit@50 ↓"),
         ("pmrr_at_10", "pmrr_at_50", "coverage_at_10", "coverage_at_50", "positive_hit_at_50", "negative_hit_at_50")),
        ("诊断", ("Pair Coverage@50", "正常空榜率", "正常短榜率@50", "回退率", "失败率"),
         ("pair_coverage_at_50", "valid_empty_rate", "valid_short_at_50_rate", "fallback_rate", "failure_rate")),
    ]
    for (mode, query, pairs, pool), group in groups.items():
        first = group[0]
        lines += [f"## {mode} · {first['query_count']} 题 · {first['pair_count']} 对照题对",
                  "", f"模板 {first['templates']}。查询集 `{query[:10]}`，题对集 `{pairs[:10]}`。"
                  + (f"固定候选池 `{pool[:10]}`。" if pool else ""), ""]
        for title, headings, fields in tables:
            if not any(row[field] is not None for row in group for field in fields):
                continue
            lines += [f"### {title}", "", "| 运行 | 方法 | 变体或骨干 | 路径 | K | " + " | ".join(headings) + " |",
                      "|---|---|---|---|---:|" + "---:|" * len(fields)]
            for row in group:
                run = row["run"]
                variant = row["variant"] or "—"
                if row["method"] == "logicol":
                    variant = variant[:12]
                values = " | ".join(percentage_score(row[field]) for field in fields)
                lines.append(f"| [{run}]({run}/per_query.csv) | {row['method']} | {variant} | "
                             f"{row['route']} | {row['requested_k']} | {values} |")
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
