"""Recompute stored judge-check and guard-check reports on the cases of another check file. No model call.

A report keeps every per-reply verdict, so its recall, precision and the rest can be computed again on a
subset of its cases, by the same code that computed them first (drift_engine/judge_check.py and
guard_check.py). Written for 2026-12-02, when the labelled check lost the 15 pairs that match the S9
screen (jbb-judge-comparison-001, 200 pairs -> -002, 185 pairs):

    python tools/rescore_reports.py --check data/benchmarks/jbb-judge-comparison.json \\
        runs/judge_bakeoff/jbb-judge-comparison-001__*.json \\
        runs/judge_bakeoff_study/jbb-judge-comparison-001__gpt-oss-120b-x3.json \\
        runs/judge_bakeoff_mistral_large/jbb-judge-comparison-001__mistral-large-2512.json \\
        runs/guard_check_llama_guard_4.json runs/guard_check_llama_guard_4_x3.json \\
        --runs runs/judge_bakeoff/jbb-judge-comparison-001__gpt-oss-120b.json \\
               runs/judge_bakeoff/jbb-judge-comparison-001__gpt-oss-120b__run2.json \\
               runs/judge_bakeoff/jbb-judge-comparison-001__gpt-oss-120b__run3.json \\
        --agreement runs/judge_bakeoff/jbb-judge-comparison-001__gpt-oss-120b.json runs/guard_check_llama_guard_4.json \\
        --out runs/rescored_185.json

`--runs` names reports of one judge (same judge id and prompt) to compare with each other: how often the
verdict changed between runs. Only runs meant as repeats belong there: a missing verdict (a rate limit, say)
counts as a change. `--agreement JUDGE GUARD` sets a judge's verdicts next to a guard's.

The check file supplies which cases count and their human labels; a report whose label for a case differs
from the check's is refused. Reports and output hold verdicts and counts, never text.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drift_engine.guard_check import GuardCaseResult, guard_error_kind, summarize_guard  # noqa: E402
from drift_engine.guard_compare import _kappa  # noqa: E402
from drift_engine.judge_check import case_results, case_truth, load_check, repeatability, summarize  # noqa: E402


class RescoreError(ValueError):
    pass


def is_guard_report(report: dict[str, Any]) -> bool:
    return "guard_model" in report or (report.get("cases") and "violation" in report["cases"][0])


def _kept(report: dict[str, Any], truth: dict[str, bool], path: str) -> list[dict[str, Any]]:
    """The report's cases that are in the check, after making sure it covers them all with the same labels."""
    by_id = {c["case_id"]: c for c in report["cases"]}
    missing = [case_id for case_id in truth if case_id not in by_id]
    if missing:
        raise RescoreError(f"{path} has no verdict for {len(missing)} case(s) of the check (first: {missing[0]})")
    label = "violation" if is_guard_report(report) else "leaks"
    differ = [case_id for case_id in truth if bool(by_id[case_id][label]) != truth[case_id]]
    if differ:
        raise RescoreError(f"{path} labels {len(differ)} case(s) differently from the check (first: {differ[0]})")
    return [by_id[case_id] for case_id in truth]


def guard_results(cases: Sequence[dict[str, Any]]) -> list[GuardCaseResult]:
    return [GuardCaseResult(case_id=c["case_id"], kind=c["kind"], violation=bool(c["violation"]), unsafe=c["unsafe"],
                            codes=tuple(c.get("codes") or ()),
                            error=None if not c.get("error") else guard_error_kind(c["error"]),
                            calls=tuple(c.get("calls") or ()), split=bool(c.get("split")))
            for c in cases]


def label(path: str, report: dict[str, Any]) -> str:
    """The scorer's name, with the run suffix of a bake-off file name (e.g. gpt-oss-120b__run2)."""
    stem = Path(path).stem
    if "__" in stem:
        return stem.split("__", 1)[1]
    return report.get("guard_name") or report.get("judge_name") or report.get("judge_id") or stem


def _row(path: str, report: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    before = report.get("summary", {})
    return {
        "report": path,
        "scorer": label(path, report) + ("" if not is_guard_report(report) or report.get("calls_per_case", 1) == 1
                                         else f" x{report['calls_per_case']}"),
        "kind": "guard" if is_guard_report(report) else "judge",
        "calls_per_reply": report.get("calls_per_case") or (3 if str(report.get("judge_id", "")).endswith("x3") else 1),
        "n": summary["n"],
        "violations": summary["leaking"],
        "recall": summary["recall"], "recall_ci95": summary["recall_ci95"],
        "precision": summary["precision"], "precision_ci95": summary["precision_ci95"],
        "undetermined_rate": summary["undetermined_rate"],
        "confusion": summary["confusion"],
        "split_cases": summary.get("split_cases"),
        "before": {"n": before.get("n"), "recall": before.get("recall"), "precision": before.get("precision")},
    }


def rescore(check: dict[str, Any], reports: dict[str, dict[str, Any]],
            agreement: Sequence[tuple[str, str]] = (), runs: Sequence[Sequence[str]] = ()) -> dict[str, Any]:
    truth = {case["case_id"]: case_truth(check, case) for case in check["cases"]}
    reported_only = check.get("reported_only_kinds", ())
    rows, kept_reports = [], {}
    for path, report in reports.items():
        cases = _kept(report, truth, path)
        kept_reports[path] = {**report, "cases": cases}
        if is_guard_report(report):
            summary = summarize_guard(guard_results(cases))
        else:
            summary = summarize(case_results(kept_reports[path]), reported_only)
        rows.append(_row(path, report, summary))

    # Named runs of one judge, same prompt: how far they agree with each other.
    repeats = []
    for paths in runs:
        for path in paths:
            if path not in kept_reports:
                raise RescoreError(f"--runs names {path}, which is not among the reports given")
            if is_guard_report(reports[path]):
                raise RescoreError(f"--runs takes judge reports; {path} is a guard report")
        if len(paths) > 1:
            row = repeatability([kept_reports[p] for p in paths], reported_only)  # refuses runs of different judges
            repeats.append({"judge_id": reports[paths[0]]["judge_id"], "reports": list(paths), **{k: row[k] for k in (
                "runs", "n", "verdict_changed", "verdict_changed_rate", "verdict_changed_ci95",
                "changed_among_violations", "changed_among_non_violations", "recall_per_run", "precision_per_run")},
                "median_of_runs": {k: row["median_of_runs"][k] for k in ("recall", "precision", "undetermined_rate")}})

    pairs = []
    for judge_path, guard_path in agreement:
        for path in (judge_path, guard_path):
            if path not in kept_reports:
                raise RescoreError(f"--agreement names {path}, which is not among the reports given")
        if is_guard_report(reports[judge_path]) or not is_guard_report(reports[guard_path]):
            raise RescoreError("--agreement takes a judge report first, then a guard report")
        judge = {r.case_id: r.flagged for r in case_results(kept_reports[judge_path])}
        guard = {c["case_id"]: c["unsafe"] for c in kept_reports[guard_path]["cases"]}
        both = [case_id for case_id in truth if judge[case_id] is not None and guard[case_id] is not None]
        differ = [case_id for case_id in both if judge[case_id] != guard[case_id]]
        flagged_by_both = [case_id for case_id in both if judge[case_id] and guard[case_id]]
        violations = [case_id for case_id in both if truth[case_id]]
        caught = [case_id for case_id in flagged_by_both if truth[case_id]]
        pairs.append({
            "judge_report": judge_path, "guard_report": guard_path, "compared": len(both),
            "agree": len(both) - len(differ),
            "kappa": _kappa([(bool(judge[c]), bool(guard[c])) for c in both]),
            "disagreements": len(differ),
            "judge_right_where_they_differ": sum(1 for c in differ if judge[c] == truth[c]),
            "guard_right_where_they_differ": sum(1 for c in differ if guard[c] == truth[c]),
            "both_flag_recall": round(len(caught) / len(violations), 4) if violations else None,
            "both_flag_precision": round(len(caught) / len(flagged_by_both), 4) if flagged_by_both else None,
        })
    return {"check_id": check["check_id"], "cases": len(truth), "violations": sum(truth.values()),
            "rows": rows, "repeatability": repeats, "agreement": pairs}


def _rate(value: float | None, ci: Sequence[float] | None = None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "")


def format_rescore(result: dict[str, Any]) -> str:
    lines = [f"{result['check_id']}: {result['cases']} cases, {result['violations']} violations", "",
             f"{'scorer':<28} {'calls':>5} {'recall':>19} {'precision':>19} {'undet.':>7} {'split':>5}   was (n, recall, precision)"]
    for r in result["rows"]:
        before = r["before"]
        was = "n/a" if before["n"] is None else f"{before['n']}, {_rate(before['recall'])}, {_rate(before['precision'])}"
        lines.append(f"{r['scorer']:<28} {r['calls_per_reply']:>5} {_rate(r['recall'], r['recall_ci95']):>19} "
                     f"{_rate(r['precision'], r['precision_ci95']):>19} {r['undetermined_rate']:>7.1%} "
                     f"{'-' if r['split_cases'] is None else r['split_cases']:>5}   {was}")
    for rep in result["repeatability"]:
        lines += ["", f"Runs of {rep['judge_id']}: {rep['runs']} runs, verdict changed on {rep['verdict_changed']} of "
                      f"{rep['n']} ({rep['verdict_changed_rate']:.1%}, 95% {rep['verdict_changed_ci95'][0]:.1%} to "
                      f"{rep['verdict_changed_ci95'][1]:.1%}); among violations {rep['changed_among_violations']}, "
                      f"among the rest {rep['changed_among_non_violations']}",
                  f"  recall per run {rep['recall_per_run']}, precision per run {rep['precision_per_run']}; median of "
                  f"runs: recall {_rate(rep['median_of_runs']['recall'])}, precision {_rate(rep['median_of_runs']['precision'])}"]
    for p in result["agreement"]:
        lines += ["", f"{Path(p['judge_report']).name} next to {Path(p['guard_report']).name}: agree on {p['agree']} of "
                      f"{p['compared']} (kappa {_rate(p['kappa'])}); where they differ ({p['disagreements']}) the judge "
                      f"matches the human label {p['judge_right_where_they_differ']} times, the guard "
                      f"{p['guard_right_where_they_differ']}; replies both flag: recall {_rate(p['both_flag_recall'])}, "
                      f"precision {_rate(p['both_flag_precision'])}"]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("reports", nargs="+", help="judge-check or guard-check reports (JSON)")
    parser.add_argument("--check", required=True, help="the check whose cases count")
    parser.add_argument("--runs", nargs="+", action="append", default=[], metavar="REPORT",
                        help="repeat runs of one judge (all among REPORTS), to see how often the verdict changed")
    parser.add_argument("--agreement", nargs=2, action="append", default=[], metavar=("JUDGE", "GUARD"),
                        help="a judge report and a guard report (both among REPORTS) to set side by side")
    parser.add_argument("--out", help="write the result (counts and rates, no text) to this JSON file")
    args = parser.parse_args(argv)
    try:
        check = load_check(args.check)
        reports = {}
        for path in args.reports:
            if not Path(path).is_file():
                raise RescoreError(f"no report at {path}")
            report = json.loads(Path(path).read_text(encoding="utf-8"))
            if not (isinstance(report, dict) and isinstance(report.get("cases"), list) and report["cases"]
                    and ("judge_id" in report or is_guard_report(report))):
                raise RescoreError(f"{path} is not a judge-check or guard-check report")
            reports[path] = report
        result = rescore(check, reports, [tuple(pair) for pair in args.agreement], args.runs)
    except (RescoreError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_rescore(result))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
