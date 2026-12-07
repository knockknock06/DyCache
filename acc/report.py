"""Score fresh predictions and assemble the accuracy table."""
import csv
from decimal import Decimal, ROUND_HALF_UP
import gzip
import json
import sys

from protocol import (
    BUDGETS, LONGBENCH, MODELS, NATIVE, REFERENCE, TASKS, archived_scores, cell_key,
    neural_scope, read_json, read_jsonl, shard_paths, text_sha, token_sha, write_json,
)

DISPLAY_NAMES = {"longchat": "LongChat-7B", "llama": "Llama-3.1-8B", "mistral": "Mistral-7B"}
TABLE_COLUMNS = ("Budget", "Model", "Method", "Qasper", "GovReport", "RepoBench-P", "SAMSum", "Avg.", "Delta")


def missing_shards(run, plan, scope):
    return [path for _, _, _, path in shard_paths(run, plan, scope)
            if not path.with_suffix(".done").exists()]


def status(run):
    plan = read_json(run / "plan.json")
    for scope in dict.fromkeys(neural_scope(model) for model in plan["models"]):
        completed = expected = 0
        for _, start, stop, path in shard_paths(run, plan, scope):
            expected += stop - start
            if path.with_suffix(".done").exists():
                completed += stop - start
        print(f"{scope}: {completed:,}/{expected:,} committed predictions")
    print(f"Profile {plan['profile']}. Planned predictions: {plan['predictions']:,}.")


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def score_scope(run, scope):
    from runtime import verify_environment
    verify_environment(scope)
    plan = read_json(run / "plan.json")
    cells = [cell for cell in plan["cells"] if neural_scope(cell["model"]) == scope]
    if not cells:
        raise ValueError(f"No {scope} cells in {run}")
    missing = missing_shards(run, plan, scope)
    if missing:
        raise RuntimeError(f"{len(missing)} {scope} shards are still unfinished. Run worker before score.")
    bench = NATIVE / "evaluation" / "LongBench" if scope == "longchat" else LONGBENCH
    sys.path.insert(0, str(bench))
    from eval import scorer

    with gzip.open(REFERENCE / "prediction_hashes.json.gz", "rt", encoding="utf-8") as stream:
        hashes = json.load(stream)
    archive = archived_scores()
    paper = read_json(REFERENCE / "pdf_scores.json")
    records = []
    data = {task: read_jsonl(run / "data" / f"{task}.jsonl") for task in {cell["task"] for cell in cells}}
    for cell in cells:
        key = cell_key(cell)
        folder = run / "predictions" / key
        predictions = [row for path in sorted(folder.glob("*.done")) for row in read_jsonl(path.with_suffix(".jsonl"))]
        if [row["sample_id"] for row in predictions] != list(range(cell["start"], cell["stop"])):
            raise ValueError(f"Incomplete or duplicated sample IDs in {folder}")
        task = cell["task"]
        for row in predictions:
            index = row["sample_id"]
            if any(row[field] != data[task][index][field] for field in ("answers", "all_classes", "length")):
                raise ValueError(f"Prediction metadata changed in {key}/{index}")
        actual = scorer(task, [row["pred"] for row in predictions], [row["answers"] for row in predictions],
                        predictions[0]["all_classes"])
        restored = cell["condition"].startswith("dycache-quest")
        reference_key = f"longchat/original-quest{cell['budget']}/{task}" if restored else key
        reference = hashes[reference_key]
        text_match = sum(text_sha(row["pred"]) == reference[row["sample_id"]]["prediction"] for row in predictions)
        if scope == "gqa":
            token_match = sum(token_sha(row["generated_ids"]) == reference[row["sample_id"]]["generated"]
                              for row in predictions)
            input_match = sum(row["input_sha256"] == reference[row["sample_id"]]["input"] for row in predictions)
        else:
            input_match = token_match = None
        reference_row = archive[reference_key]
        paper_score = reference_row["paper_score"]
        if restored:
            paper_condition = f"cskv-quest{cell['budget']}"
            paper_score = f"{paper['longchat'][paper_condition][task]:.2f}"
        expected_score = None if plan["profile"] == "smoke" else (
            paper_score if restored else reference_row["reference_score"]
        )
        matches = (text_match == len(predictions) and (expected_score is None or Decimal(str(actual)) == Decimal(expected_score))
                   and (scope == "longchat" or token_match == input_match == len(predictions)))
        reference_source = (f"Prediction hashes: {reference_key}; score: Table II" if restored
                            else reference_row["source"])
        records.append(dict(model=cell["model"], condition=cell["condition"], task=task, count=len(predictions),
                            score=f"{actual:.2f}", reference_score=expected_score, reference_source=reference_source,
                            paper_pdf_score=None if expected_score is None else paper_score,
                            text_matches=text_match, token_matches=token_match, input_matches=input_match, matches=matches))
        print(key, records[-1]["score"], f"{text_match}/{len(predictions)} text hashes match", flush=True)
    write_json(run / f"scores-{scope}.json", records)


def rounded(number, places):
    return str(number.quantize(Decimal(places), rounding=ROUND_HALF_UP))


def assemble_rows(scores, models):
    for budget in BUDGETS:
        for model in models:
            quest_mean = None
            dycache = "dycache" if model == "longchat" else "cskv"
            for condition, method in ((f"original-quest{budget}", "Quest"),
                                      (f"{dycache}-quest{budget}", "Quest+DyCache"),
                                      ("original-dense", "Dense")):
                values = [scores.get(f"{model}/{condition}/{task}") for task in TASKS]
                mean = sum(map(Decimal, values)) / len(TASKS) if all(value is not None for value in values) else None
                delta = rounded(mean - quest_mean, ".001") if method == "Quest+DyCache" and mean is not None and quest_mean is not None else ""
                if method == "Quest":
                    quest_mean = mean
                yield dict(zip(TABLE_COLUMNS, (budget, DISPLAY_NAMES[model], method, *values,
                    rounded(mean, ".01") if mean is not None else "", delta)))


def render_table(out, scores, models, name="table2"):
    rows = list(assemble_rows(scores, models))
    write_csv(out / f"{name}.csv", TABLE_COLUMNS, rows)
    with (out / f"{name}.md").open("w", encoding="utf-8") as md, (out / f"{name}.tex").open("w", encoding="utf-8") as tex:
        md.write("| " + " | ".join(TABLE_COLUMNS) + " |\n")
        md.write("|" + "|".join(["---"] * len(TABLE_COLUMNS)) + "|\n")
        tex.write("\\begin{tabular}{rllrrrrrr}\n\\hline\n")
        tex.write(" & ".join((*TABLE_COLUMNS[:-1], r"$\Delta$")) + r" \\" + "\n\\hline\n")
        for row in rows:
            values = [str(row[column]) if row[column] not in (None, "") else "—" for column in TABLE_COLUMNS]
            md.write("| " + " | ".join(values) + " |\n")
            tex.write(" & ".join("--" if value == "—" else value for value in values) + r" \\" + "\n")
        tex.write("\\hline\n\\end{tabular}\n")


def collect_table(run, verify):
    plan = read_json(run / "plan.json")
    scopes = dict.fromkeys(neural_scope(model) for model in plan["models"])
    records = []
    for scope in scopes:
        path = run / f"scores-{scope}.json"
        if not path.exists():
            raise FileNotFoundError(f"Run score --scope {scope} before assembling the table.")
        records.extend(read_json(path))
    scores = {"/".join(row[k] for k in ("model", "condition", "task")): row["score"] for row in records}
    expected = {cell_key(cell): cell["stop"] - cell["start"] for cell in plan["cells"]}
    if scores.keys() != expected.keys() or len(records) != len(expected) or any(
        row["count"] != expected["/".join(row[k] for k in ("model", "condition", "task"))] for row in records
    ):
        raise ValueError("Score files do not cover the planned cells and sample counts")
    write_csv(run / "scores.csv", tuple(records[0]), records)
    if plan["profile"] != "smoke":
        render_table(run, scores, plan["models"])
    exact = sum(row["matches"] for row in records)
    write_json(run / "summary.json", dict(profile=plan["profile"], cells=len(records), predictions=plan["predictions"],
                                         matches=exact, unmatched=len(records) - exact))
    print(f"{exact}/{len(records)} cells match the packaged score and prediction references.")
    if verify and exact != len(records):
        raise SystemExit(1)


def reference_table(out):
    score = {key: row["reference_score"] for key, row in archived_scores().items()}
    paper = read_json(REFERENCE / "pdf_scores.json")
    for budget in BUDGETS:
        paper["longchat"][f"dycache-quest{budget}"] = paper["longchat"].pop(f"cskv-quest{budget}")
    paper_scores = {f"{model}/{condition}/{task}": f"{value:.2f}"
                    for model, conditions in paper.items() for condition, tasks in conditions.items()
                    for task, value in tasks.items()}
    paper_only = {f"longchat/dycache-quest{budget}/{task}" for budget in BUDGETS for task in TASKS}
    if score.keys() != paper_scores.keys() - paper_only or any(
        value != paper_scores[key] for key, value in score.items()
    ):
        raise ValueError("Archived scores differ from the Table II reference")
    render_table(out, paper_scores, MODELS, name="table2-reference")
    print(f"Verified and wrote the Table II reference to {out}")
