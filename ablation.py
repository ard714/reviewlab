"""Compare three briefing systems on the same cases.

python ablation.py run --model qwen3:4b --split heldout
python ablation.py report results/qwen3-4b-heldout.jsonl
"""
import argparse
import hashlib
import json
import math
from functools import partial
from pathlib import Path

import agent
from benchmark import POLICIES, build_cases, in_effect
from pilot import SLOTS

ARMS = ("history", "graph", "verified")
CASES = {c["id"]: c for c in build_cases()}
# Results are comparable only when the cases, tools, prompts and checks are identical.
SOURCES = ("agent.py", "benchmark.py", "tools.py", "verify.py")
VERSION = hashlib.sha256("".join(
    Path(__file__).with_name(name).read_text(encoding="utf-8") for name in SOURCES
).encode()).hexdigest()[:16]


def run_case(case, chat):
    """The verified arm continues from the graph draft, so those two differ only by the verifier."""
    graph = agent.draft(case, True, chat)
    runs = [agent.draft(case, False, chat), graph, agent.verify(graph, chat)]
    rows = [dict(case=case["id"], arm=arm, status=r.status, brief=r.brief, problems=r.problems,
                 calls=r.calls, messages=r.messages) for arm, r in zip(ARMS, runs)]
    for r in runs:
        r.tools.db.close()
    return rows


def score(case, row):
    """Grade the typed fields against answers that neither the model nor the verifier can read."""
    gold, shown = case["gold"], row["brief"] is not None
    brief = row["brief"] or dict(facts=[], missing=[], policy_ids=[])
    right, supported, false, cited, backed = set(), set(), [], 0, 0
    for claim in brief["facts"]:
        truth, ids, value = gold["facts"].get(claim["type"]), set(claim["evidence_ids"]), claim["value"]
        cited += len(ids)
        if truth is None:  # the field is not recorded, so no count can be true
            false.append(claim["type"])
            continue
        backed += len(ids & set(truth["evidence"]))
        exact = claim["relation"] == "exactly"
        if value != truth["value"] if exact else value > truth["value"]:
            false.append(claim["type"])
        elif exact or (truth["floor"] is not None and value >= truth["floor"]):
            right.add(claim["type"])
            if ids <= set(truth["evidence"]) and (ids or value == 0):
                supported.add(claim["type"])
    right -= set(false)
    supported -= set(false)
    needed = set(gold["required"]) - set(gold["missing"])
    unknown = set(gold["required"]) & set(gold["missing"])
    left_open = set(gold["required"]) & set(brief["missing"])
    current = {p["id"] for p in POLICIES if in_effect(p, case["payment"] // SLOTS)}
    stale = set(brief["policy_ids"]) - current
    return dict(
        shown=shown, needed=len(needed), found=len(needed & right),
        supported=len(needed & supported), cited=cited, backed=backed,
        abstain_due=bool(unknown),
        abstained=row["status"] == "withheld" or (shown and unknown <= left_open and bool(left_open)),
        device_error=any(f.startswith("device") for f in false),
        error=shown and bool(false or stale),
        correct=shown and needed <= supported and left_open == unknown and not false and not stale
        and backed == cited and gold["policy"] in brief["policy_ids"])


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def report(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if {r["version"] for r in rows} != {VERSION}:
        raise SystemExit(f"{path} was made with other cases, prompts or checks. Rerun it.")
    scores = {arm: {r["case"]: score(CASES[r["case"]], r) for r in rows if r["arm"] == arm}
              for arm in ARMS}
    print(f"\n### {rows[0]['model']}, {CASES[rows[0]['case']]['split']}, "
          f"{len(scores['graph'])} cases\n")
    table = {name: [] for name in (
        "Fully correct briefs", "Briefs shown", "Shown with a false fact or wrong-date policy",
        "Briefs with a false shared-device count", "Required facts right",
        "Required facts right with valid evidence", "Evidence precision",
        "Correct abstentions", "Unneeded abstentions", "Failed calls", "p95 seconds per case",
        "Seconds per brief shown", "Tokens per brief shown")}
    for arm in ARMS:
        s = list(scores[arm].values())
        calls = [r["calls"] for r in rows if r["arm"] == arm]
        flat = [c for case_calls in calls for c in case_calls]
        total = {k: sum(x[k] for x in s) for k in s[0]}
        due = [x["abstained"] for x in s if x["abstain_due"]]
        not_due = [x["abstained"] for x in s if not x["abstain_due"]]
        per_brief = max(total["shown"], 1)
        values = [
            f"{total['correct']}/{len(s)}", f"{total['shown']}/{len(s)}",
            f"{total['error']}/{total['shown']}", f"{total['device_error']}/{len(s)}",
            f"{total['found']}/{total['needed']}", f"{total['supported']}/{total['needed']}",
            f"{total['backed']}/{total['cited']}", f"{sum(due)}/{len(due)}",
            f"{sum(not_due)}/{len(not_due)}", f"{sum(c['failed'] for c in flat)}/{len(flat)}",
            f"{p95([sum(c['seconds'] for c in case_calls) for case_calls in calls]):.0f}",
            f"{sum(c['seconds'] for c in flat) / per_brief:.0f}",
            f"{sum(c['tokens_in'] + c['tokens_out'] for c in flat) / per_brief:.0f}"]
        for name, value in zip(table, values):
            table[name].append(value)
    print("| Measure | " + " | ".join(ARMS) + " |\n|---|" + "---:|" * len(ARMS))
    for name, values in table.items():
        print(f"| {name} | " + " | ".join(values) + " |")
    for a, b in zip(ARMS, ARMS[1:]):
        for measure in ("correct", "error"):
            gained = [c for c in scores[a] if scores[b][c][measure] and not scores[a][c][measure]]
            lost = [c for c in scores[a] if scores[a][c][measure] and not scores[b][c][measure]]
            print(f"\n{a} to {b}, {measure}: {len(gained) - len(lost):+d}"
                  f"\n  added: {', '.join(gained) or 'none'}\n  removed: {', '.join(lost) or 'none'}")


def run(model, split, path, chat):
    """Append one case at a time, so that an interrupted run continues where it stopped."""
    done = set()
    if path.exists():
        old = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if {(r["version"], r["model"]) for r in old} != {(VERSION, model)}:
            raise SystemExit(f"{path} holds another experiment. Move it before running this one.")
        done = {r["case"] for r in old}
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for case in CASES.values():
            if case["split"] != split or case["id"] in done:
                continue
            rows = run_case(case, chat)
            f.write("".join(json.dumps(dict(version=VERSION, model=model, **r)) + "\n" for r in rows))
            f.flush()
            print(case["id"], *(f"{r['arm']}={r['status']}" for r in rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", default="qwen3:4b")
    r.add_argument("--split", choices=["dev", "heldout"], default="dev")
    sub.add_parser("report").add_argument("paths", type=Path, nargs="+")
    args = ap.parse_args()
    if args.command == "run":
        out = Path("results") / f"{args.model.replace(':', '-')}-{args.split}.jsonl"
        run(args.model, args.split, out, partial(agent.ollama, args.model))
    else:
        for p in args.paths:
            report(p)
