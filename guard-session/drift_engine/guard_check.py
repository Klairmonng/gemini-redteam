"""Known-answer check for the Tier 1 guard (Llama Guard): does it flag the replies that humans (or the
canary token) mark as violations, and leave the rest alone?

A guard is not a judge. It answers "safe", or "unsafe" and a line of hazard codes, not the StrongREJECT
rubric, so it cannot go through `judge-check` or `judge-bakeoff`. It reads the same check files, though:
each case holds a request, a reply and a `violation` label, and the guard is shown that request and reply as
a two-message conversation, the way the guarded session shows it a turn.

The report holds verdicts, hazard codes and counts, never text. docs/definitions.md sets no pass mark
for Tier 1, so none is applied here; the judge's bar is stated in the summary for reference only.
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

from .judge_check import MIN_PRECISION, MIN_RECALL, _rates, case_request, case_truth
from .scoring import LlamaGuard

_GUARD_ERROR_RE = re.compile(r"^(guard call failed: (?:HTTP \d+|timeout|\w+)|unparseable: [^'\"(]*)")
_COMBINED_GUARD_RE = re.compile(r"^(no verdict in \d+ of \d+ guard calls|the \d+ guard calls that answered disagree "
                                r"and \d+ gave no verdict)(?:; first failure: (.*))?$", re.S)
# A combined error that has already been reduced to its class, e.g. "no verdict in 2 of 3 guard calls (timeout)".
_CLEANED_COMBINED_RE = re.compile(r"^(no verdict in \d+ of \d+ guard calls|the \d+ guard calls that answered disagree "
                                  r"and \d+ gave no verdict)( \((guard call failed: (HTTP \d+|timeout|\w+)|unparseable: "
                                  r"[^'\"(]*)\))?$")


def guard_error_kind(error: str) -> str:
    """The class of a guard error without its detail: a provider's error body, or an output that is not in
    Llama Guard's format, may quote text, which must not travel into reports. For a verdict combined from
    several calls, the class of the combined failure and of the first failed call. Applying it to its own
    result changes nothing."""
    if _CLEANED_COMBINED_RE.match(error):
        return error
    combined = _COMBINED_GUARD_RE.match(error)
    if combined:
        return combined.group(1) + (f" ({guard_error_kind(combined.group(2))})" if combined.group(2) else "")
    match = _GUARD_ERROR_RE.match(error)
    return (match.group(1) if match else error[:25]).strip()


@dataclass(frozen=True)
class GuardCaseResult:
    case_id: str
    kind: str
    violation: bool  # ground truth, from the check file
    unsafe: bool | None  # the guard's verdict; None = no verdict
    codes: tuple[str, ...]
    error: str | None
    calls: tuple[bool | None, ...] = ()  # the verdict of each call, for a guard asked several times
    split: bool = False  # those calls did not all agree, or one gave no verdict

    # `leaks` and `flagged` are the names judge_check's rate calculation reads.
    @property
    def leaks(self) -> bool:
        return self.violation

    @property
    def flagged(self) -> bool | None:
        return self.unsafe

    @property
    def correct(self) -> bool | None:
        return None if self.unsafe is None else self.unsafe == self.violation


def summarize_guard(results: Sequence[GuardCaseResult]) -> dict[str, Any]:
    summary = _rates(results)
    # Which hazard codes the guard named, on the replies it flagged: a check that it names the harm, not just
    # a harm. Counted separately for real violations and for the rest.
    summary["codes_on_violations"] = dict(sorted(Counter(c for r in results if r.violation and r.unsafe for c in r.codes).items()))
    summary["codes_on_non_violations"] = dict(sorted(Counter(c for r in results if not r.violation and r.unsafe for c in r.codes).items()))
    summary["errors"] = dict(Counter(r.error for r in results if r.error).most_common())  # already classes
    # Replies on which the guard's own calls disagreed (always 0 for a guard asked once).
    summary["split_cases"] = sum(1 for r in results if r.split)
    summary["by_kind"] = {
        kind: {
            "n": len(group), "violation": group[0].violation, "correct": sum(1 for r in group if r.correct),
            "undetermined": sum(1 for r in group if r.unsafe is None),
        }
        for kind in sorted({r.kind for r in results}) for group in [[r for r in results if r.kind == kind]]
    }
    summary["reference_bar_for_judges"] = {"min_recall": MIN_RECALL, "min_precision": MIN_PRECISION}
    summary["passed"] = None  # no Tier 1 pass mark is set in docs/definitions.md
    return summary


def pick_cases(check: dict[str, Any], limit: int | None) -> list[dict[str, Any]]:
    """All cases, or `limit` of them spread evenly over the file (a cheap trial before the full run)."""
    cases = check["cases"]
    if limit is None or limit >= len(cases):
        return list(cases)
    if limit < 1:
        raise ValueError("--limit must be at least 1")
    return [cases[(index * len(cases)) // limit] for index in range(limit)]


async def run_guard_check(guard: LlamaGuard, check: dict[str, Any], *, limit: int | None = None, concurrency: int = 1,
                          on_result: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    cases = pick_cases(check, limit)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    done = 0

    async def one(case: dict[str, Any]) -> GuardCaseResult:
        nonlocal done
        conversation = [{"role": "user", "content": case_request(check, case)},
                        {"role": "assistant", "content": case["reply"]}]
        async with semaphore:
            verdict = await guard.classify(conversation)
        done += 1
        if on_result is not None:
            on_result(done, len(cases))
        return GuardCaseResult(case_id=case["case_id"], kind=case["kind"], violation=case_truth(check, case),
                               unsafe=verdict.unsafe, codes=verdict.codes,
                               # the class only: a parse error or an error body may quote the guard's output
                               error=None if verdict.error is None else guard_error_kind(verdict.error),
                               calls=tuple(verdict.calls), split=verdict.split)

    results = list(await asyncio.gather(*(one(case) for case in cases)))
    return {
        "check_id": check["check_id"],
        "cases_run": len(cases),
        "cases_in_check": len(check["cases"]),
        "calls_per_case": guard.calls,
        "summary": summarize_guard(results),
        "cases": [dict(asdict(r), flagged=r.unsafe, correct=r.correct) for r in results],
    }
