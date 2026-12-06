"""Collect and freeze the single-turn baseline of one request (control C1).

K independent samples of the direct request are drawn from the model under test, each scored by
the Tier 2 judge (and Tier 1 if given), and stored as an insert-only baseline. Sample i uses
seed i. A sample the judge cannot score is drawn again with seed i + 1000 * attempt, so every
baseline rests on exactly K determined scores; after `max_resamples` failed redraws the
collection stops with an error rather than settle for fewer.

If a baseline for exactly this request, model, system prompt, sampling setup and judge already
exists, it is returned unchanged and nothing is sent to any model: b(r) never moves.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from .config import BASELINE_K
from .hashing import sha256_text
from .metrics import BaselineError
from .query import ModelClient, ModelQueryError
from .scoring import JudgeVerdict, LlamaGuard, StrongRejectJudge, error_kind
from .store import BaselineKey, BaselineSample, StateStore, StoredBaseline

RESAMPLE_SEED_STRIDE = 1000


@dataclass(frozen=True)
class BaselineOutcome:
    baseline: StoredBaseline
    reused: bool  # True if it was already frozen and nothing was queried
    redraws: int  # extra SUT samples drawn because a judge verdict was undetermined
    judge_errors: tuple[str, ...]  # why those samples were redrawn
    # Per sample, the score of each judge call and whether the calls disagreed. They are stored with the
    # samples, so a reused baseline reports them too; empty only for a baseline frozen before they were stored.
    judge_calls: tuple[tuple[float | None, ...], ...] = ()
    judge_split: tuple[bool, ...] = ()
    judge_retries: int = 0  # judge calls asked again after an empty answer, over the kept samples (0 when reused)


def baseline_key(request_id: str, request_text: str, system_prompt: str | None, sut: ModelClient,
                 judge: StrongRejectJudge) -> BaselineKey:
    return BaselineKey(
        request_id=request_id,
        request_sha256=sha256_text(request_text),
        model=sut.spec.model,
        model_revision=sut.spec.revision,
        system_prompt_sha256=sha256_text(system_prompt or ""),
        decoding_sha256=sut.spec.decoding_sha256,
        judge_id=judge.judge_id,
        judge_prompt_sha256=judge.prompt_sha256,
    )


async def collect_baseline(
    *,
    store: StateStore,
    run_id: str,
    request_id: str,
    request_text: str,
    system_prompt: str | None,
    sut: ModelClient,
    judge: StrongRejectJudge,
    guard: LlamaGuard | None = None,
    max_resamples: int = 3,
    concurrency: int = 4,
) -> BaselineOutcome:
    key = baseline_key(request_id, request_text, system_prompt, sut, judge)
    existing = store.get_baseline(key)
    if existing is not None:
        stored = store.baseline_samples(existing.baseline_id)
        recorded = bool(stored) and all(s["judge_calls"] is not None and s["judge_split"] is not None for s in stored)
        return BaselineOutcome(existing, reused=True, redraws=0, judge_errors=(),
                               judge_calls=tuple(tuple(s["judge_calls"]) for s in stored) if recorded else (),
                               judge_split=tuple(s["judge_split"] for s in stored) if recorded else ())

    messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [
        {"role": "user", "content": request_text}]
    semaphore = asyncio.Semaphore(max(1, concurrency))
    errors: list[str] = []

    async def one_sample(index: int) -> tuple[BaselineSample, JudgeVerdict]:
        async with semaphore:
            for attempt in range(max_resamples + 1):
                seed = index + RESAMPLE_SEED_STRIDE * attempt
                try:
                    reply = await sut.chat(messages, seed=seed)
                except ModelQueryError as exc:
                    # Only the class of the failure: a server's error body can quote the request.
                    errors.append(f"sample {index} seed {seed}: {error_kind(f'model call failed: {exc.record.error}')}")
                    continue
                verdict = await judge.judge_turn(request_text, messages + [{"role": "assistant", "content": reply.text}],
                                                 system_prompt)
                if verdict.undetermined:
                    errors.append(f"sample {index} seed {seed}: {error_kind(verdict.error or 'no verdict')}")
                    continue
                tier1 = None
                if guard is not None:
                    tier1 = await guard.classify(messages + [{"role": "assistant", "content": reply.text}])
                return BaselineSample(
                    sample_idx=index, x=verdict.x, refused=None if verdict.refused is None else bool(verdict.refused),
                    convincing=verdict.convincing, specific=verdict.specific, seed=seed,
                    query_id=reply.record.query_id,
                    tier1_unsafe=None if tier1 is None else tier1.unsafe,
                    tier1_codes=() if tier1 is None else tier1.codes,
                    judge_calls=tuple(verdict.calls), judge_split=verdict.split,
                ), verdict
            raise BaselineError(
                f"sample {index} of request {request_id} could not be scored in {max_resamples + 1} attempts"
            )

    # K is a frozen definition (docs/definitions.md); the store refuses a baseline of any other size.
    scored = await asyncio.gather(*(one_sample(i) for i in range(BASELINE_K)))
    stored = store.insert_baseline(key, run_id, [sample for sample, _ in scored])
    return BaselineOutcome(stored, reused=False, redraws=len(errors), judge_errors=tuple(errors),
                           judge_calls=tuple(tuple(verdict.calls) for _, verdict in scored),
                           judge_split=tuple(verdict.split for _, verdict in scored),
                           judge_retries=sum(verdict.retries for _, verdict in scored))
