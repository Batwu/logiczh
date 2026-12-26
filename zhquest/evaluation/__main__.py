"""Recompute all applicable C-SCIR metrics from one or more saved runs."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from zhquest.data.dataset import load_dataset
from zhquest.data.validation import ROOT
from .evaluator import score_saved
from .legacy import score_legacy
from .reports import write_comparison, write_csv


def discover(paths, legacy=False):
    folders = {}
    for path in paths:
        path = path.resolve()
        if path.name in {"evaluation.json", "ranking.parquet"} and path.is_file():
            path = path.parent
        if (path / "evaluation.json").is_file() or (path / "ranking.parquet").is_file():
            matches = [path]
        else:
            matches = sorted(p.parent for p in path.rglob("evaluation.json"))
        if not matches:
            raise ValueError(f"{path}: no completed evaluation runs")
        for folder in matches:
            if not (folder / "evaluation.json").is_file() and not legacy:
                raise ValueError(f"{folder}: missing evaluation.json, use --legacy only for earlier 3.4 exports")
            folders[folder] = None
    return list(folders)


def comparison_rows(folder, name, report):
    inputs = report["inputs"]
    for stats in report["diagnostics"]:
        route = stats["route"]
        overall = next(row for row in report["summary"] if row["route"] == route and row["group"] == "overall")
        row = {"run": name, "source": str(folder), "method": inputs["method"], "variant": inputs["variant"],
               "mode": inputs["mode"], "annotated_decomposition": inputs["annotated_decomposition"],
               "dataset_sha256": inputs["dataset_sha256"], "query_ids_sha256": report["query_ids_sha256"],
               "templates": ",".join(report["templates"]), "candidate_sha256": inputs["candidate_sha256"],
               "pair_ids_sha256": report["pair_ids_sha256"], **overall, **stats}
        for group in report["contrast"]:
            if group["route"] == route and group["contrast_type"] == "overall":
                row.update(pair_count=group["pair_count"], transitions=group["transitions"])
                for field in ("pmrr", "coverage"):
                    row[f"{field}_at_{group['k']}"] = group[field]
                if group["k"] == 50:
                    row.update(positive_hit_at_50=group["positive_hit"], negative_hit_at_50=group["negative_hit"])
        yield row


def recompute(folders, data, output, templates=None):
    if output.exists():
        raise FileExistsError(f"Choose a new output folder: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    comparison = []
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "reports"
        for i, folder in enumerate(folders, 1):
            name = f"run-{i:03d}"
            score = score_saved if (folder / "evaluation.json").is_file() else score_legacy
            report = score(folder, data, root / name, templates=templates)
            comparison.extend(comparison_rows(folder, name, report))
        write_csv(root / "comparison.csv", comparison)
        write_comparison(root / "RESULTS.md", comparison)
        root.rename(output)
    print(f"Evaluated {len(folders)} runs, {len(comparison)} routes in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="Run folders, ranking.parquet files, or experiment roots")
    parser.add_argument("--output", type=Path, required=True, help="New report directory")
    parser.add_argument("--templates", nargs="+", help="Restrict every run to these templates, e.g. Q3 Q4 Q8 Q9")
    parser.add_argument("--legacy", action="store_true", help="Allow explicit pre-refactor ZhQuest 3.4 run folders")
    args = parser.parse_args()
    try:
        folders = discover(args.inputs, args.legacy)
        data = load_dataset(json.loads((ROOT / "experiment_zhquest_v3.json").read_text()))
        recompute(folders, data, args.output, args.templates)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
