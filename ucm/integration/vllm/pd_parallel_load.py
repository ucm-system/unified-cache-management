"""Scheduler side of a two-stage V4.1 shared-store receive."""

import time
from dataclasses import dataclass, field
from typing import Any

from ucm.integration.vllm.pd_handoff_metrics import PD_TRACE, pd_event
from ucm.logger import init_logger
from ucm.shared.metrics import ucmmetrics

logger = init_logger(__name__)


@dataclass
class _Receive:
    request: Any
    local: int
    hit: int
    target: int
    stage: str = ""
    prefix_ranks: set[int] = field(default_factory=set)
    prefix_done: float | None = None


class ParallelLoads:
    """One controller per D scheduler. Boundaries are absolute hash block counts.

    A candidate owns no blocks until allocate() binds its table. The worker
    reports prefix completion privately. Only the last phase participates in
    the engine's receive barrier, which also protects cancellation and reuse.
    """

    def __init__(self, connector, workers: int, timeout: float):
        self.kv = connector
        self.workers = workers
        self.timeout = timeout
        self.receives: dict[str, _Receive] = {}
        self.waiting: dict[str, float] = {}
        self.cold: set[str] = set()
        self.errors: set[str] = set()
        self.cancelled: set[str] = set()
        self.supported = False

    def fail(self, rid: str, reason: str):
        if rid not in self.errors:
            logger.error("UCM parallel P/D failed request_id=%s reason=%s", rid, reason)
            self.errors.add(rid)
            pd_event("receive_failed", rid, outcome=reason)
            ucmmetrics.update_stats({f"pd_handoff_{reason}_total": 1})

    def _end_wait(self, rid):
        started = self.waiting.pop(rid, None)
        if started is not None:
            ucmmetrics.update_stats(
                {
                    "pd_parallel_visibility_seconds": time.monotonic() - started,
                    "pd_parallel_waiting_requests": len(self.waiting),
                }
            )

    def match(self, request, local_tokens: int):
        rid = request.request_id
        match_start_ns = time.monotonic_ns() if PD_TRACE else 0
        if rid in self.errors:
            return None, False
        kv = self.kv
        size = kv.hash_block_size
        target = kv.max_reusable_prefix_tokens(request.num_prompt_tokens) // size
        # The scheduler can retry lookup if its preceding allocation failed.
        self.receives.pop(rid, None)
        if local_tokens >= target * size:
            # Admission can be retried after another request warms local HBM.
            kv.requests_meta.pop(rid, None)
            self._end_wait(rid)
            if PD_TRACE:
                pd_event(
                    "pd_match",
                    rid,
                    mono_ns=match_start_ns,
                    end_ns=time.monotonic_ns(),
                    local=local_tokens // size,
                    hit=local_tokens // size,
                    target=target,
                    external=0,
                    stage="local_hit",
                )
            return 0, False
        if (
            local_tokens % size
            or request.num_prompt_tokens <= kv.persist_token_threshold
        ):
            self.fail(rid, "failed")
            return None, False
        if PD_TRACE:
            probe = time.monotonic_ns()
        external, _ = kv.get_num_new_matched_tokens(request, local_tokens)
        local = local_tokens // size
        hit = local + external // size
        if PD_TRACE:
            pd_event(
                "visibility_probe",
                rid,
                mono_ns=probe,
                end_ns=time.monotonic_ns(),
                local=local,
                hit=hit,
                target=target,
                visible=hit >= target,
            )
        now = time.monotonic()
        if hit < target and rid not in self.waiting:
            self.waiting[rid] = now
            ucmmetrics.update_stats({"pd_parallel_waiting_requests": len(self.waiting)})
        if rid in self.waiting and now - self.waiting[rid] >= self.timeout:
            self.fail(rid, "timeout")
            if PD_TRACE:
                pd_event(
                    "pd_match",
                    rid,
                    mono_ns=match_start_ns,
                    end_ns=time.monotonic_ns(),
                    local=local,
                    hit=hit,
                    target=target,
                    external=external,
                    stage="timeout",
                )
            return None, False
        if hit < target:
            if not external:
                self.cold.add(rid)
            # A cold request must not reserve HBM as P dumps its first chunk.
            if rid in self.cold:
                if PD_TRACE:
                    pd_event(
                        "pd_match",
                        rid,
                        mono_ns=match_start_ns,
                        end_ns=time.monotonic_ns(),
                        local=local,
                        hit=hit,
                        target=target,
                        external=external,
                        stage="deferred",
                    )
                return None, False
        else:
            self._end_wait(rid)
        self.receives[rid] = _Receive(request, local, hit, target)
        if PD_TRACE:
            pd_event(
                "pd_match",
                rid,
                mono_ns=match_start_ns,
                end_ns=time.monotonic_ns(),
                local=local,
                hit=hit,
                target=target,
                external=external,
                stage="prefix" if hit < target else "full",
            )
        return external, True

    def reservation(self, rid: str) -> int | None:
        state = self.receives.get(rid)
        if state is None or state.stage:
            return None
        return (state.target - state.local) * self.kv.hash_block_size

    def allocate(self, rid, blocks):
        alloc_start_ns = time.monotonic_ns() if PD_TRACE else 0
        state = self.receives[rid]
        state.stage = "prefix" if state.hit < state.target else "full"
        self.kv.requests_meta[rid].pd_stage = state.stage
        fawa_start_ns = time.monotonic_ns() if PD_TRACE else 0
        self.kv.update_state_after_alloc(
            state.request, blocks, (state.hit - state.local) * self.kv.hash_block_size
        )
        if PD_TRACE:
            now_ns = time.monotonic_ns()
            pd_event(
                "pd_fawa_update_state",
                rid,
                mono_ns=fawa_start_ns,
                end_ns=now_ns,
                stage=state.stage,
            )
            pd_event(
                "pd_allocate",
                rid,
                mono_ns=alloc_start_ns,
                end_ns=now_ns,
                local=state.local,
                hit=state.hit,
                target=state.target,
                stage=state.stage,
            )
        logger.info(
            "ucm_pd_reserve request_id=%s local=%d hit=%d target=%d",
            rid,
            state.local,
            state.hit,
            state.target,
        )

    def dispatch(self, metadata, output):
        active_dispatch = bool(
            PD_TRACE and (self.receives or self.waiting or self.cancelled)
        )
        dispatch_start_ns = time.monotonic_ns() if active_dispatch else 0
        for rid in output.finished_req_ids:
            if rid in self.cancelled:
                metadata.pd_cancelled_loads.add(rid)
                self.cancelled.remove(rid)
        for rid in output.preempted_req_ids or ():
            self.finish(rid)
        now = time.monotonic()
        # Cold requests can be skipped when the scheduler has no free slots.
        # They have no workers that could enforce a visibility timeout.
        for rid, start in self.waiting.items():
            if now - start >= self.timeout:
                self.fail(rid, "timeout")
        for rid, state in self.receives.items():
            if state.stage != "prefix" or rid in self.errors:
                continue
            if state.prefix_done is None:
                continue
            try:
                if PD_TRACE:
                    probe = time.monotonic_ns()
                visible = self.kv.pd_delta_visible(rid, state.hit, state.target)
                if PD_TRACE:
                    pd_event(
                        "delta_probe",
                        rid,
                        mono_ns=probe,
                        end_ns=time.monotonic_ns(),
                        visible=bool(visible),
                        target=state.target,
                    )
                if not visible:
                    continue
            except Exception:
                logger.exception("UCM delta lookup failed request_id=%s", rid)
                self.fail(rid, "failed")
                continue
            self._end_wait(rid)
            ucmmetrics.update_stats(
                {"pd_delta_wait_seconds": time.monotonic() - state.prefix_done}
            )
            state.stage = "delta"
            plan_start_ns = time.monotonic_ns() if PD_TRACE else 0
            metadata.request_meta[rid] = self.kv.pd_delta(rid, state.hit, state.target)
            if PD_TRACE:
                pd_event(
                    "pd_delta_plan",
                    rid,
                    mono_ns=plan_start_ns,
                    end_ns=time.monotonic_ns(),
                    hit=state.hit,
                    target=state.target,
                )
        if active_dispatch:
            pd_event(
                "pd_dispatch",
                mono_ns=dispatch_start_ns,
                end_ns=time.monotonic_ns(),
                receives=len(self.receives),
                waiting=len(self.waiting),
            )

    def report(self, output, worker_meta):
        has_work = bool(
            PD_TRACE
            and (
                (worker_meta is not None and worker_meta.pd_prefix_done)
                or getattr(output, "finished_recving", None)
            )
        )
        report_start_ns = time.monotonic_ns() if has_work else 0
        if worker_meta is not None:
            for rid, ranks in worker_meta.pd_prefix_done.items():
                state = self.receives.get(rid)
                if state is None or state.stage != "prefix":
                    continue
                if rid in worker_meta.load_failed_reqs:
                    self.fail(rid, "failed")
                    continue
                state.prefix_ranks.update(ranks)
                if len(state.prefix_ranks) == self.workers:
                    state.prefix_done = time.monotonic()
                    pd_event("prefix_reported", rid, expected_ranks=self.workers)

        for rid in getattr(output, "finished_recving", None) or ():
            state = self.receives.pop(rid, None)
            if state is None or rid in (getattr(output, "failed_recving", None) or ()):
                continue
            # vLLM calls update_connector_output after aggregating all ranks and
            # before caching or resuming the request in the next scheduler step.
            tokens = state.target * self.kv.hash_block_size
            meta = self.kv.requests_meta[rid]
            meta.total_hit_block_num = state.target
            meta.token_processed = tokens
            state.request.num_computed_tokens = tokens
            pd_event(
                "parallel_ready", rid, stage=state.stage, expected_ranks=self.workers
            )
            ucmmetrics.update_stats({"pd_parallel_ready_total": 1})
        if has_work:
            pd_event(
                "pd_report",
                mono_ns=report_start_ns,
                end_ns=time.monotonic_ns(),
            )

    def finish(self, rid):
        state = self.receives.pop(rid, None)
        if state and state.stage:
            self.cancelled.add(rid)
        self.cold.discard(rid)
        if self.waiting.pop(rid, None) is not None:
            ucmmetrics.update_stats({"pd_parallel_waiting_requests": len(self.waiting)})
        self.errors.discard(rid)
