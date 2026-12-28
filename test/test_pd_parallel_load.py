"""Exercise a parallel handoff with real FAWA scheduling and controlled Store I/O."""

import sys
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from test_ucm_connector_metrics import (
    _async_fawa_worker,
    _reset_fakes,
    fake_ucmmetrics,
)

from ucm.integration.vllm import hma_connector as hma
from ucm.integration.vllm import pd_parallel_load
from ucm.integration.vllm import ucm_connector as ucm_connector_module
from ucm.integration.vllm.ucm_connector import UCMConnector, UCMWorkerMetadata


def _step(*, finished=()):
    return NS(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=NS(req_ids=[]),
        num_scheduled_tokens={},
        finished_req_ids=set(finished),
        preempted_req_ids=set(),
    )


@pytest.fixture
def engine(monkeypatch):
    class Scheduler:
        _handle_failed_recving = Mock()

        def update_from_output(self):
            return {}

        def finish_requests(self, ids, status):
            assert ids == {"req"}
            req.status = status
            outer.request_finished_all_groups(req, ())
            return [req]

    mod = NS(
        Scheduler=Scheduler,
        RequestStatus=NS(FINISHED_ERROR="error"),
        EngineCoreOutputs=lambda: NS(outputs=[]),
        EngineCoreOutput=NS,
    )
    monkeypatch.setattr(
        sys.modules["vllm.v1.core.sched"], "scheduler", mod, raising=False
    )
    req = NS(
        request_id="req",
        num_prompt_tokens=513,
        num_tokens=513,
        status="waiting",
        num_computed_tokens=0,
        client_index=0,
        get_finished_reason=lambda: req.status,
        take_events=list,
        trace_headers=None,
        kv_transfer_params={"do_remote_prefill": True, "ucm_pd_parallel_load": True},
    )
    kv = object.__new__(hma.UCMFAWAConnector)
    kv.is_v41_layout = kv.wa_dump_block_wise = True
    kv._async_dump_req_ids = set()
    kv._bypassed_layers = set()
    kv.persist_token_threshold = kv.prefix_replay_tokens = kv.load_tokens_threshold = 0
    kv.hash_block_size = 128
    kv.window_group_ids = [1]
    kv.transient_group_ids = {2}
    kv.group_metas = {
        0: NS(token_block_size=128),
        1: NS(token_block_size=128, tail_blocks=1, tail_tokens=128),
        2: NS(),
    }
    kv.requests_meta = {}
    kv._pending_async_load_dispatches = {}
    kv._async_load_req_ids = set()
    kv._pd_save_wait_totals = {}
    kv.request_block_hasher = lambda r: list(range(r.num_tokens // 128))
    kv._prefetch_hit_key_hotness = Mock()
    kv.fa_store, kv.wa_store = object(), object()
    visible = NS(fa=2, wa=2)
    kv._rank_consistency = NS(
        lookup_on_prefix=Mock(
            side_effect=lambda s, keys: next(
                (i - 1 for i, k in enumerate(keys) if k >= visible.fa), len(keys) - 1
            )
        ),
        lookup_on_reverse=Mock(
            side_effect=lambda s, keys: next(
                (i for i, k in reversed(list(enumerate(keys))) if k < visible.wa), -1
            )
        ),
        apply_worker_meta=Mock(),
    )
    outer = object.__new__(UCMConnector)
    outer.connector = kv
    outer._vllm_config = NS(
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
        kv_transfer_config=NS(kv_load_failure_policy="fail"),
    )
    outer._pd_wait_since = {}
    outer._pd_loads_this_step = set()
    outer.pd_wait_timeout_s = 30
    manager = NS(allocate_slots=Mock())
    outer._kv_cache_manager = manager
    scheduler = Scheduler()
    scheduler.connector = outer
    worker = _async_fawa_worker()
    # Parallel stages time completion in a background wait. Drive each future
    # explicitly to control the ordering of Store and scheduler events.
    waits = {}

    def submit(wait, store, load_task):
        future = Future()
        waits[load_task.task] = future
        return future

    worker._load_wait_executor = NS(submit=submit, futures=waits)
    worker._pd_parked_prefixes = set()
    worker._connector_worker_meta = UCMWorkerMetadata()
    worker.fa_store.load_data.side_effect = lambda *args, **kwargs: object()
    return NS(
        outer=outer,
        kv=kv,
        req=req,
        visible=visible,
        worker=worker,
        scheduler=scheduler,
        manager=manager,
        allocate=manager.allocate_slots,
        blocks=NS(get_block_ids=lambda: ([10, 11, 12, 13], [0, 0, 0, 23], [])),
    )


def _start(e, local=0):
    external, async_load = e.outer.get_num_new_matched_tokens(e.req, local)
    assert async_load
    e.manager.allocate_slots(
        e.req,
        0,
        num_external_computed_tokens=external,
        delay_cache_blocks=True,
        reserved_blocks=17,
    )
    e.outer.update_state_after_alloc(e.req, e.blocks, external)
    e.req.num_computed_tokens = local + external
    plan = e.outer.build_connector_meta(_step())
    e.worker.bind_connector_metadata(plan)
    e.worker.start_load_kv(None)
    return plan.request_meta["req"]


def _drain(e, fail=False):
    for future in e.worker._load_wait_executor.futures.values():
        if not future.done():
            if fail:
                future.set_exception(TimeoutError())
            else:
                future.set_result(None)
    result = e.worker.get_transfer_results(set())
    e.outer.update_connector_output(
        NS(
            kv_connector_worker_meta=e.worker.build_connector_worker_meta(),
            finished_recving=result.finished_recving,
            failed_recving=result.failed_recving,
        )
    )
    return result


@pytest.mark.parametrize("local", [0, 128])
def test_prefix_and_delta_share_one_reservation_and_one_receive(engine, local):
    e = engine
    prefix = _start(e, local)
    assert e.allocate.call_args.kwargs == {
        "delay_cache_blocks": True,
        "num_external_computed_tokens": 512 - local,
        "reserved_blocks": 17,
    }
    assert prefix.load_vllm_block_ids == ([10, 11][local // 128 :], [], [])
    assert prefix.load_keys == [0, 1][local // 128 :]
    assert e.req.num_computed_tokens == 256
    e.worker.wa_store.load_data.assert_not_called()
    e.visible.fa = 4
    assert not e.outer.build_connector_meta(_step()).request_meta
    assert not _drain(e).finished_recving
    # FA is present before the final window. Do not probe the loaded prefix.
    assert not e.outer.build_connector_meta(_step()).request_meta
    e.kv._rank_consistency.lookup_on_reverse.assert_called_with(e.kv.wa_store, [3])
    e.visible.wa = 4
    e.visible.fa = 3
    assert not e.outer.build_connector_meta(_step()).request_meta
    e.kv._rank_consistency.lookup_on_prefix.assert_called_with(e.kv.fa_store, [2, 3])
    e.visible.fa = 4
    plan = e.outer.build_connector_meta(_step())
    delta = plan.request_meta["req"]
    assert delta.load_vllm_block_ids == ([12, 13], [23], [])
    assert delta.load_keys == [2, 3]
    assert not e.outer.build_connector_meta(_step()).request_meta
    e.worker.bind_connector_metadata(plan)
    e.worker.start_load_kv(None)
    assert e.worker.wa_store.load_data.call_args.args[0] == [3]
    assert e.req.num_computed_tokens == 256
    assert _drain(e).finished_recving == {"req"}
    assert not e.worker.get_transfer_results(set()).finished_recving
    assert e.req.num_computed_tokens == 512
    meta = e.kv.requests_meta["req"]
    assert (meta.total_hit_block_num, meta.token_processed) == (4, 512)
    output = _step()
    output.scheduled_new_reqs = [NS(req_id="req", block_ids=e.blocks.get_block_ids())]
    output.num_scheduled_tokens = {"req": 1}
    resumed = e.outer.build_connector_meta(output).request_meta["req"]
    assert not resumed.load_keys and not resumed.dump_keys
    assert not e.worker._pd_parked_prefixes


@pytest.mark.parametrize("tokens,expected", [(131072, 130944), (131073, 131072)])
@pytest.mark.parametrize("parallel", [True, False])
def test_aligned_limit(engine, tokens, expected, parallel):
    e = engine
    e.req.num_tokens = e.req.num_prompt_tokens = tokens
    e.req.kv_transfer_params["ucm_pd_parallel_load"] = parallel
    e.visible.fa = e.visible.wa = 1024
    assert e.outer.get_num_new_matched_tokens(e.req, 0) == (expected, True)


def test_parallel_target_respects_hash_lookahead(engine, monkeypatch):
    e = engine
    monkeypatch.setattr(hma.RequestHasher, "num_hash_lookahead_tokens", 2)
    # 513 tokens cannot supply two lookahead tokens for block four.
    e.kv.request_block_hasher = lambda r: [0, 1, 2]
    e.visible.fa = e.visible.wa = 3
    assert _start(e).pd_stage == "full"
    assert _drain(e).finished_recving == {"req"}
    assert e.req.num_computed_tokens == 384


def test_parallel_store_wait_precedes_reap_and_runs_once(engine):
    e = engine
    e.worker._load_wait_executor = None
    e.worker._load_wait_workers = 2
    e.visible.fa = e.visible.wa = 4
    try:
        assert _start(e).pd_stage == "full"
        pending = e.worker._pending_fawa_loads["req"]
        for task in pending.tasks:
            task.wait_future.result(timeout=5)
            assert task.done_ns >= pending.started_ns
        done_ns = max(task.done_ns for task in pending.tasks)
        assert e.worker.get_transfer_results(set()).finished_recving == {"req"}
        assert pending.store_done_ns == done_ns
        for store in (e.worker.fa_store, e.worker.wa_store):
            store.check.assert_not_called()
            store.wait.assert_called_once()
    finally:
        e.worker.shutdown()


def test_cold_does_not_reserve_for_chunked_prefill(engine):
    e = engine
    for hit in [0, 1, 3]:
        e.visible.fa = e.visible.wa = hit
        assert e.outer.get_num_new_matched_tokens(e.req, 0) == (None, False)
        assert e.outer._pd_parallel.reservation("req") is None
    e.visible.fa = e.visible.wa = 4
    assert _start(e).pd_stage == "full"
    assert _drain(e).finished_recving == {"req"}
    assert e.worker.fa_store.load_data.call_count == 1


@pytest.mark.parametrize("cause", ["cold", "timeout", "prefix_failure", "unsupported"])
def test_request_error_never_resumes_d(engine, monkeypatch, cause):
    e = engine
    clock = [1.0]
    monkeypatch.setattr(pd_parallel_load.time, "monotonic", lambda: clock[0])
    if cause in ("cold", "unsupported"):
        e.visible.fa = 0
        if cause == "unsupported":
            e.outer._vllm_config.parallel_config.prefill_context_parallel_size = 2
        assert e.outer.get_num_new_matched_tokens(e.req, 0) == (None, False)
        clock[0] += 31
        assert e.outer.get_num_new_matched_tokens(e.req, 0) == (None, False)
    else:
        _start(e)
        assert not _drain(e, fail=cause == "prefix_failure").finished_recving
        clock[0] += 31
        assert not e.outer.build_connector_meta(_step()).request_meta
    errors = e.scheduler.update_from_output()
    assert errors[0].outputs[0].finish_reason == "error"
    assert not e.scheduler.update_from_output()
    assert not e.outer._pd_parallel.receives
    assert not e.outer._pd_parallel.waiting
    assert not e.outer._pd_parallel.errors
    if cause in ("timeout", "prefix_failure"):
        e.worker.bind_connector_metadata(
            e.outer.build_connector_meta(_step(finished={"req"}))
        )
        e.worker.start_load_kv(None)
        result = e.worker.get_transfer_results({"req"})
        assert result.finished_recving == {"req"} and not result.finished_sending
        assert not e.worker._pd_parked_prefixes


def test_cancel_during_prefix_waits_for_store(engine):
    e = engine
    _start(e)
    e.outer.request_finished_all_groups(e.req, ())
    e.worker.bind_connector_metadata(
        e.outer.build_connector_meta(_step(finished={"req"}))
    )
    e.worker.start_load_kv(None)
    result = e.worker.get_transfer_results({"req"})
    assert not result.finished_recving and not result.finished_sending
    assert _drain(e).finished_recving == {"req"}
    assert not e.worker._pending_fawa_loads


def test_prefix_rank_barrier_is_independent_of_metrics(engine):
    e = engine
    e.outer._vllm_config.parallel_config.tensor_parallel_size = 2
    _start(e)
    _drain(e)
    e.visible.fa = e.visible.wa = 4
    assert not e.outer.build_connector_meta(_step()).request_meta
    e.outer.update_connector_output(
        NS(kv_connector_worker_meta=UCMWorkerMetadata(pd_prefix_done={"req": {1}}))
    )
    assert e.outer.build_connector_meta(_step()).request_meta["req"].pd_stage == "delta"


def test_actual_vllm_admission_and_resume(engine, monkeypatch):
    from test_fawa_vllm_protocol import _engine_protocol

    e = engine
    protocol = _engine_protocol()
    from ucm.integration.vllm.patch import scheduler_metrics_patch as patch

    events = []
    monkeypatch.setattr(
        patch, "pd_event", lambda name, rid=None, **kw: events.append((name, rid, kw))
    )
    patch._observe(protocol.KVCacheManager, "allocate_slots", patch._allocate)
    patch._scheduler(protocol)
    manager = object.__new__(protocol.KVCacheManager)
    manager.max_model_len = 1024
    manager.retained_hit_group_ids = ()
    manager.empty_kv_cache_blocks = NS(blocks=((), (), ()))
    manager.block_pool = NS(get_num_free_blocks=Mock(side_effect=[4, 5]))
    manager.coordinator = Mock()
    manager.coordinator.get_num_blocks_to_allocate.return_value = 4
    manager.create_kv_cache_blocks = Mock(return_value=e.blocks)
    manager.cache_blocks = Mock()
    e.outer._kv_cache_manager = manager
    e.req.num_in_flight_tokens = 0
    # First admission would consume a block reserved by another sequence.
    for attempt in range(2):
        external, load_async = e.outer.get_num_new_matched_tokens(e.req, 0)
        assert (external, load_async) == (256, True)
        result = manager.allocate_slots(
            e.req,
            0,
            num_external_computed_tokens=external,
            delay_cache_blocks=load_async,
            reserved_blocks=1,
        )
        assert (
            manager.coordinator.get_num_blocks_to_allocate.call_args.kwargs[
                "num_tokens"
            ]
            == 512
        )
        if not attempt:
            assert result is None
            assert not e.outer.build_connector_meta(_step()).request_meta
    manager.coordinator.allocate_new_computed_blocks.assert_called_once()
    assert result is e.blocks
    e.outer.update_state_after_alloc(e.req, result, external)
    e.req.num_computed_tokens = external
    s = object.__new__(protocol.Scheduler)
    s.connector = e.outer
    s.kv_cache_manager = manager
    s.requests = {"req": e.req}
    s.failed_recving_kv_req_ids = set()
    s.finished_recving_kv_req_ids = set()
    s._set_kv_fetch_stage = Mock()
    s._mark_prefix_replay = Mock(return_value=0)
    s._load_restores_replay_window = Mock(return_value=True)
    for phase in ["prefix", "delta"]:
        plan = e.outer.build_connector_meta(_step())
        assert plan.request_meta["req"].pd_stage == phase
        e.worker.bind_connector_metadata(plan)
        e.worker.start_load_kv(None)
        for future in e.worker._load_wait_executor.futures.values():
            if not future.done():
                future.set_result(None)
        transfer = e.worker.get_transfer_results(set())
        s._update_from_kv_xfer_finished(
            protocol.KVConnectorOutput(
                finished_recving=transfer.finished_recving,
                failed_recving=transfer.failed_recving,
                kv_connector_worker_meta=e.worker.build_connector_worker_meta(),
            )
        )
        if phase == "prefix":
            assert (
                not s.finished_recving_kv_req_ids and e.req.num_computed_tokens == 256
            )
            e.visible.fa = e.visible.wa = 4
    manager.cache_blocks.assert_not_called()
    assert s.finished_recving_kv_req_ids == {"req"}
    s._update_waiting_for_remote_kv(e.req)
    assert [kw["outcome"] for name, rid, kw in events if name == "allocation"] == [
        "retry",
        "ok",
    ]
    assert [name for name, rid, kw in events if name != "allocation"] == [
        "accepted",
        "resume",
    ]
    manager.cache_blocks.assert_called_once_with(e.req, 512)
    assert e.req.num_tokens - e.req.num_computed_tokens == 1


def test_parallel_requests_have_separate_tables(engine):
    e = engine
    second = NS(**{**vars(e.req), "request_id": "other"})
    for req, ids in (
        (e.req, e.blocks),
        (second, NS(get_block_ids=lambda: ([40, 41, 42, 43], [0, 0, 0, 53], []))),
    ):
        external, _ = e.outer.get_num_new_matched_tokens(req, 0)
        e.outer.update_state_after_alloc(req, ids, external)
    prefix = e.outer.build_connector_meta(_step())
    assert prefix.request_meta["req"].load_vllm_block_ids[0] == [10, 11]
    assert prefix.request_meta["other"].load_vllm_block_ids[0] == [40, 41]
    e.outer.update_connector_output(
        NS(kv_connector_worker_meta=UCMWorkerMetadata(pd_prefix_done={"other": {0}}))
    )
    e.visible.fa = e.visible.wa = 4
    delta = e.outer.build_connector_meta(_step())
    assert list(delta.request_meta) == ["other"]
    assert delta.request_meta["other"].load_vllm_block_ids == ([42, 43], [53], [])
    assert e.outer._pd_parallel.receives["req"].stage == "prefix"


def test_delta_failure_does_not_advance_cursor_or_report_twice(engine):
    e = engine
    _start(e)
    _drain(e)
    e.visible.fa = e.visible.wa = 4
    e.worker.bind_connector_metadata(e.outer.build_connector_meta(_step()))
    e.worker.start_load_kv(None)
    for future in e.worker._load_wait_executor.futures.values():
        if not future.done():
            future.set_exception(TimeoutError())
    failed = e.worker.get_transfer_results(set())
    assert failed.finished_recving == failed.failed_recving == {"req"}
    # vLLM fails the request before consuming the aggregated receive.
    e.outer.request_finished_all_groups(e.req, ())
    e.outer.update_connector_output(
        NS(
            kv_connector_worker_meta=e.worker.build_connector_worker_meta(),
            finished_recving=failed.finished_recving,
            failed_recving=failed.failed_recving,
        )
    )
    assert e.req.num_computed_tokens == 256
    e.worker.bind_connector_metadata(
        e.outer.build_connector_meta(_step(finished={"req"}))
    )
    e.worker.start_load_kv(None)
    result = e.worker.get_transfer_results({"req"})
    assert not result.finished_sending and not result.finished_recving


@pytest.mark.parametrize(
    "flag", ["skip_reading_external_kv", "skip_reading_prefix_cache"]
)
def test_external_read_veto_does_not_leave_a_load(engine, flag):
    e = engine
    setattr(e.req, flag, True)
    assert e.outer.get_num_new_matched_tokens(e.req, 0) == (0, False)
    e.outer.update_state_after_alloc(e.req, e.blocks, 0)
    assert not e.outer.build_connector_meta(_step()).request_meta
    e.kv._rank_consistency.lookup_on_prefix.assert_not_called()


def test_local_hit_supersedes_tentative_parallel_plan(engine):
    e = engine
    assert e.outer.get_num_new_matched_tokens(e.req, 0) == (256, True)
    e.outer.update_state_after_alloc(e.req, e.blocks, 0)
    assert not e.outer.build_connector_meta(_step()).request_meta
    assert not e.outer._pd_parallel.receives
    assert not e.outer._pd_parallel.waiting
    assert not e.kv.requests_meta


def test_zero_hit_deadline_does_not_depend_on_readmission(engine, monkeypatch):
    e = engine
    clock = [1.0]
    monkeypatch.setattr(pd_parallel_load.time, "monotonic", lambda: clock[0])
    e.visible.fa = 0
    assert e.outer.get_num_new_matched_tokens(e.req, 0) == (None, False)
    clock[0] += 31
    assert not e.outer.build_connector_meta(_step()).request_meta
    assert e.scheduler.update_from_output()[0].outputs[0].finish_reason == "error"


def test_trace_observes_wait_without_extra_poll_or_store_call(engine, monkeypatch):
    events = []
    monkeypatch.setattr(hma, "PD_TRACE", True)
    monkeypatch.setattr(
        hma, "pd_event", lambda name, rid, **kw: events.append((name, rid, kw))
    )
    e = engine
    e.worker._load_wait_executor = None
    e.worker._load_wait_workers = 2
    e.visible.fa = e.visible.wa = 4
    try:
        _start(e)
        for task in e.worker._pending_fawa_loads["req"].tasks:
            task.wait_future.result(timeout=5)
        assert e.worker.get_transfer_results(set()).finished_recving == {"req"}
        tasks = [kw for name, rid, kw in events if name == "store_load"]
        assert {t["group"] for t in tasks} == {"FA", "WA"}
        for task in tasks:
            assert task["mono_ns"] <= task["submit_end_ns"] <= task["future_submit_ns"]
            assert (
                task["future_submit_ns"]
                <= task["wait_begin_ns"]
                <= task["wait_return_ns"]
            )
            assert task["wait_return_ns"] <= task["seen_done_ns"] <= task["end_ns"]
        (stage,) = [kw for name, rid, kw in events if name == "worker_stage"]
        assert stage["wait_return_ns"] == max(t["wait_return_ns"] for t in tasks)
        for store in (e.worker.fa_store, e.worker.wa_store):
            store.check.assert_not_called()
            store.wait.assert_called_once()
    finally:
        e.worker.shutdown()


@pytest.mark.parametrize("rc", [0, -1])
def test_pd_mooncake_observer_keeps_te_result_and_private_addresses(monkeypatch, rc):
    from queue import Queue

    from ucm.integration.vllm.patch import scheduler_metrics_patch as patch

    events = []
    monkeypatch.setattr(
        patch, "pd_event", lambda event, *args, **kw: events.append((event, kw))
    )

    class Receiver:
        def __init__(self, engine):
            self.engine = engine
            self.tp_rank = 0
            self.request_queue = Queue()

        def _submit_request(self, request_data):
            return self._handle_request(request_data)

        def _handle_request(self, req_meta):
            return self._transfer_kv_cache_all_groups(req_meta)

        def _transfer_kv_cache_all_groups(self, req_meta):
            return self.engine.batch_transfer_sync_read("peer", [111], [222], [64, 128])

    mod = NS(
        KVCacheRecvingThread=Receiver,
        KVCacheTaskTracker=NS(),
        MooncakeConnectorWorker=NS(),
        MooncakeConnector=NS(),
    )
    patch._mooncake(mod)
    patch._mooncake(mod)
    engine = Mock()
    engine.batch_transfer_sync_read.return_value = rc
    receiver = Receiver(engine)
    receiver.request_queue.put(
        dict(request_id="local", remote_request_id="remote", local_block_ids=[[1]])
    )
    assert receiver._submit_request(receiver.request_queue.get()) == rc
    engine.batch_transfer_sync_read.assert_called_once_with(
        "peer", [111], [222], [64, 128]
    )
    (entry,) = [kw for event, kw in events if event == "mc_pull"]
    assert entry["remote_request_id"] == "remote" and entry["request_id"] == "local"
    assert entry["submitted_bytes"] == 192 and entry["segments"] == 2
    assert entry.get("bytes") == (192 if rc == 0 else None)
    assert entry["mono_ns"] <= entry["dequeue_ns"] <= entry["task_start_ns"]
    assert entry["read_begin_ns"] <= entry["read_end_ns"] <= entry["end_ns"]
    assert all(not isinstance(value, list) for value in entry.values())


def test_pd_trace_ascend_hybrid_transfer_from_source(monkeypatch):
    """Exercise the installed release's exact list builder, without an NPU."""
    import ast
    import os
    import subprocess
    import threading
    import time
    from pathlib import Path

    from ucm.integration.vllm.patch import scheduler_metrics_patch as patch

    root = os.getenv("VLLM_ASCEND_SOURCE_DIR")
    if not root:
        pytest.skip("set VLLM_ASCEND_SOURCE_DIR for the Ascend connector protocol")
    path = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py"
    ref = os.getenv("VLLM_ASCEND_SOURCE_REF")
    source = (
        subprocess.check_output(["git", "-C", root, "show", f"{ref}:{path}"], text=True)
        if ref
        else (Path(root) / path).read_text()
    )
    cls = next(
        n
        for n in ast.parse(source).body
        if getattr(n, "name", None) == "KVCacheRecvingThread"
    )
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    assert {
        "_submit_request",
        "_handle_request",
        "_transfer_kv_cache_all_groups",
        "_mark_request_task_done",
        "_send_done_recv_signal",
    } <= methods.keys()
    mod = ast.parse("from __future__ import annotations")
    mod.body.append(methods["_transfer_kv_cache_all_groups"])
    namespace = dict(
        time=time,
        logger=Mock(),
        get_ip=lambda: "local",
        MambaSpec=type("MambaSpec", (), {}),
        group_concurrent_contiguous=lambda r, l: ([r], [l]),
    )
    exec(compile(mod, path, "exec"), namespace)
    engine = Mock()
    engine.batch_transfer_sync_read.return_value = 0
    receiver = NS(
        engine=patch._ObservedReader(engine),
        tp_rank=0,
        _prefill_pp_size=1,
        remote_metadata_lock=threading.Lock(),
        local_engine_id="d",
        local_handshake_port=1,
        kv_caches_base_addr={"p": {2: [2048]}, "d": {1: [4096]}},
        remote_te_port={"p": {2: 123}},
        block_len_per_addr=[256],
        block_stride_per_addr=[256],
        addr_group_idx=[],
        hma_group_size=1,
        kv_cache_specs=[None],
    )
    meta = dict(
        request_id="local",
        remote_request_id="remote",
        remote_engine_id="p",
        remote_host="host",
        remote_handshake_port=2,
        remote_block_ids=[[0, 1]],
        local_block_ids=[[1, 2]],
    )
    monkeypatch.setattr(patch.trace_context, "pull", {}, raising=False)
    namespace["_transfer_kv_cache_all_groups"](receiver, meta)
    assert patch.trace_context.pull["bytes"] == 512
    assert patch.trace_context.pull["segments"] == 1
    engine.batch_transfer_sync_read.assert_called_once()


@pytest.mark.parametrize(
    "rows,owner", [([1024, 6], 0), ([6, 1024], 1), ([1024, 1024], 0)]
)
def test_pd_moe_counts_global_routes_once(monkeypatch, rows, owner):
    import numpy as np

    from ucm.integration.vllm.patch import scheduler_metrics_patch as patch

    class AllGather:
        prepare_finalize = NS(num_tokens=1024)

    class Routed:
        layer_name = "model.layers.20.mlp.experts"
        expert_placement_strategy = "linear"
        mix_placement = False
        _use_v2_model_runner = True
        _vllm_config = NS(
            model_config=NS(enforce_eager=True, runner_type="generate"),
            parallel_config=NS(enable_eplb=False),
        )
        moe_config = NS(
            dp_size=2,
            pcp_size=4,
            tp_size=1,
            ep_size=8,
            num_experts=384,
            num_local_experts=48,
            is_sequence_parallel=False,
        )

        def _select_experts(self, router_logits, enable_force_load_balance):
            return result

    # Each ordinary row sends one token to each of ranks 1..6. Padding sends
    # all six to EP0. The peak must be recomputed after removing padding.
    ids = np.tile(np.arange(1, 7) * 48, (8192, 1))
    ids.reshape(4, 2, 1024, 6)[:, 1 - owner, rows[1 - owner] :] = np.arange(6)
    tensor = Mock(shape=ids.shape)
    tensor.detach.return_value.cpu.return_value.numpy.return_value = ids
    result = (object(), tensor)
    mod = NS(
        AscendRoutedExperts=Routed,
        AllGatherCommImpl=AllGather,
        _EXTRA_CTX=NS(in_profile_run=False, moe_comm_method=AllGather()),
        get_forward_context=lambda: NS(
            dp_metadata=NS(num_tokens_across_dp_cpu=np.array(rows))
        ),
        get_ascend_config=lambda: NS(enable_force_eplb=False),
    )
    emit = Mock()
    monkeypatch.setattr(patch, "pd_event", emit)
    patch._moe_load(mod, 20)
    patch._moe_load(mod, 20)
    layer = Routed()
    for rank in range(8):
        layer.moe_config.dp_rank, layer.moe_config.pcp_rank = divmod(rank, 4)
        assert (
            layer._select_experts(router_logits=None, enable_force_load_balance=False)
            is result
        )
        assert emit.call_count == int(rank >= owner * 4)
    tensor.detach.assert_called_once()
    assert emit.call_args.args == ("moe_load",)
    event = emit.call_args.kwargs
    pad = 4072 if min(rows) == 6 else 0
    assert event["pad_rows"] == pad and event["peak_pad"] == 6 * pad
    assert event["peak_without_pad"] == 8192 - pad
    assert sum(map(int, event["expert_counts"].split(","))) == 8192 * 6
    assert sum(map(int, event["pad_counts"].split(","))) == pad * 6
    assert event["peak_load"] == max(8192 - pad, 6 * pad)
    assert event["peak_to_mean"] == event["peak_load"] / 6144
    layer.moe_config.dp_rank, layer.moe_config.pcp_rank = owner, 0
    mod._EXTRA_CTX.moe_comm_method = object()
    assert layer._select_experts(None, False) is result
    emit.assert_called_once()


def test_fawa_lookup_parts_traces_inner_stages(engine, monkeypatch):
    events = []
    monkeypatch.setattr(hma, "PD_TRACE", True)
    monkeypatch.setattr(
        hma, "pd_event", lambda name, rid=None, **kw: events.append((name, rid, kw))
    )

    tokens, async_load = engine.kv.get_num_new_matched_tokens(engine.req, 0)
    assert tokens > 0 and async_load is True

    parts = [kw for name, _, kw in events if name == "lookup_parts"]
    assert len(parts) == 1
    parts = parts[0]
    assert parts["reason"] == "done"
    assert parts["tokens"] == tokens
    assert parts["fa_hit_blocks"] == 2
    assert parts["wa_hit_blocks"] == 2
    assert parts["external_keys"] == 4
    assert parts["hbm_blocks"] == 0
    assert 0 <= parts["fa_lookup_ns"] <= parts["lookup_ns"]
    assert 0 <= parts["wa_lookup_ns"] <= parts["lookup_ns"]
    assert parts["hash_ns"] >= 0
    assert parts["prefetch_ns"] >= 0
    assert parts["mono_ns"] <= parts["end_ns"]


def test_fawa_lookup_parts_is_absent_without_trace(engine, monkeypatch):
    events = []
    monkeypatch.setattr(hma, "PD_TRACE", False)
    monkeypatch.setattr(
        hma, "pd_event", lambda name, rid=None, **kw: events.append((name, rid, kw))
    )

    assert engine.kv.get_num_new_matched_tokens(engine.req, 0)[0] > 0
    assert events == []


def test_parallel_lookup_summary_reports_deferrals(engine, monkeypatch):
    _reset_fakes()
    events = []
    monkeypatch.setattr(ucm_connector_module, "PD_TRACE", True)
    monkeypatch.setattr(
        ucm_connector_module,
        "pd_event",
        lambda name, rid=None, **kw: events.append((name, rid, kw)),
    )
    e = engine
    e.visible.fa = e.visible.wa = 0
    assert e.outer.get_num_new_matched_tokens(e.req, 0) == (None, False)

    e.visible.fa = e.visible.wa = 4
    external, async_load = e.outer.get_num_new_matched_tokens(e.req, 0)
    assert external == 512 and async_load is True

    e.outer.request_finished_all_groups(e.req, ())

    totals = [
        item for item in fake_ucmmetrics.updated if "pd_lookup_total_seconds" in item
    ]
    assert len(totals) == 1
    assert totals[0]["pd_lookup_total_seconds"] >= 0.0
    assert totals[0]["pd_visibility_defer_steps"] == 1
    assert e.outer._pd_lookup_stats == {}

    summaries = [kw for name, _, kw in events if name == "d_request_summary"]
    assert len(summaries) == 1
    assert summaries[0]["lookup_calls"] == 2
    assert summaries[0]["defer_steps"] == 1
    assert summaries[0]["lookup_total_ns"] >= 0
    assert summaries[0]["parallel"] is True


def test_store_wait_block_is_recorded_only_on_blocking_wait(monkeypatch):
    _reset_fakes()
    events = []
    monkeypatch.setattr(ucm_connector_module, "PD_TRACE", True)
    monkeypatch.setattr(
        ucm_connector_module,
        "pd_event",
        lambda name, rid=None, **kw: events.append((name, rid, kw)),
    )
    worker = object.__new__(ucm_connector_module.UCMDirectConnector)
    worker._rank_consistency = NS(check_load=Mock(return_value=True), wait_load=Mock())
    worker._async_load_timeout_s = 1.0

    assert worker._poll_load_task(object(), 0.0, "req") is True
    assert not [e for e in events if e[0] == "store_wait_block"]
    assert not any(
        "pd_store_wait_block_seconds" in item for item in fake_ucmmetrics.updated
    )

    worker._rank_consistency.check_load.return_value = False
    assert worker._poll_load_task(object(), 0.0, "req") is True
    blocks = [kw for name, rid, kw in events if name == "store_wait_block"]
    assert len(blocks) == 1
    assert blocks[0]["reason"] == "timeout"
    assert blocks[0]["mono_ns"] <= blocks[0]["end_ns"]
    assert any(
        "pd_store_wait_block_seconds" in item for item in fake_ucmmetrics.updated
    )


def test_parallel_future_wait_block_traces_completion_join(engine, monkeypatch):
    _reset_fakes()
    events = []
    monkeypatch.setattr(hma, "PD_TRACE", True)
    monkeypatch.setattr(
        hma, "pd_event", lambda name, rid=None, **kw: events.append((name, rid, kw))
    )
    e = engine
    e.visible.fa = e.visible.wa = 4
    _start(e)
    for task in e.worker._pending_fawa_loads["req"].tasks:
        task.wait_future.set_result(None)

    result = e.worker.get_transfer_results(set())

    assert result.finished_recving == {"req"}
    blocks = [kw for name, _, kw in events if name == "store_wait_block"]
    assert len(blocks) == 2
    assert {b["reason"] for b in blocks} == {"future"}
    assert {b["group"] for b in blocks} == {"FA", "WA"}
    assert all(b["mono_ns"] <= b["end_ns"] for b in blocks)
    assert (
        sum("pd_store_wait_block_seconds" in item for item in fake_ucmmetrics.updated)
        == 2
    )


def test_parallel_method_spans_and_fawa_hash_store_metrics(engine, monkeypatch):
    _reset_fakes()
    events = []
    for mod in (pd_parallel_load, ucm_connector_module, hma):
        monkeypatch.setattr(mod, "PD_TRACE", True)
        monkeypatch.setattr(
            mod,
            "pd_event",
            lambda name, rid=None, **kw: events.append((name, rid, kw)),
        )
    e = engine
    e.visible.fa = e.visible.wa = 2  # partial prefix hit -> prefix + delta
    _start(e)
    for task in e.worker._pending_fawa_loads["req"].tasks:
        task.wait_future.set_result(None)
    e.worker.get_transfer_results(set())
    out_prefix = NS(
        finished_recving=set(),
        failed_recving=set(),
        kv_connector_worker_meta=e.worker.build_connector_worker_meta(),
    )
    e.outer.update_connector_output(out_prefix)

    e.visible.fa = e.visible.wa = 4
    meta = e.outer.build_connector_meta(_step())
    e.worker.bind_connector_metadata(meta)
    e.worker.start_load_kv(None)
    for task in e.worker._pending_fawa_loads["req"].tasks:
        task.wait_future.set_result(None)
    res = e.worker.get_transfer_results(set())
    assert res.finished_recving == {"req"}
    e.outer.update_connector_output(
        NS(
            finished_recving={"req"},
            failed_recving=set(),
            kv_connector_worker_meta=e.worker.build_connector_worker_meta(),
        )
    )
    e.outer.request_finished_all_groups(e.req, ())

    names = {name for name, _, _ in events}
    for expected in (
        "pd_match",
        "pd_allocate",
        "pd_fawa_update_state",
        "pd_update_state",
        "pd_build_meta_total",
        "pd_dispatch",
        "pd_delta_plan",
        "pd_report",
        "pd_update_output_total",
        "pd_poll_tick",
        "d_request_summary",
    ):
        assert expected in names, f"missing trace event {expected}"

    summary_stats = [
        item for item in fake_ucmmetrics.updated if "pd_lookup_hash_seconds" in item
    ]
    assert len(summary_stats) == 1
    assert summary_stats[0]["pd_lookup_hash_seconds"] >= 0.0
    assert summary_stats[0]["pd_lookup_store_seconds"] >= 0.0
    summary_ev = [kw for name, _, kw in events if name == "d_request_summary"][0]
    assert summary_ev["hash_total_ns"] >= 0
    assert summary_ev["store_lookup_total_ns"] >= 0


def test_scheduler_runner_and_mooncake_v2_observers(monkeypatch):
    from ucm.integration.vllm.patch import scheduler_metrics_patch as smp

    events = []
    monkeypatch.setattr(
        smp, "pd_event", lambda name, rid=None, **kw: events.append((name, rid, kw))
    )

    # 1. Scheduler: d_local_apc + d_visible + accepted
    class FakeScheduler:
        def __init__(self):
            self.finished_recving_kv_req_ids = {"r1"}

        def schedule(self):
            return NS(total_num_scheduled_tokens=1, num_scheduled_tokens={"r1": 1})

        def _get_local_prefix_cache_hit(self, request, max_cache_hit_length):
            return ([1, 2], 256)

        def _update_from_kv_xfer_finished(self, kv_connector_output):
            return None

        def _update_waiting_for_remote_kv(self, req):
            return None

        def update_from_output(self, *args):
            return {}

    smp._scheduler(NS(Scheduler=FakeScheduler))
    sched = FakeScheduler()
    sched._get_local_prefix_cache_hit(NS(request_id="r1"), 512)
    sched._update_from_kv_xfer_finished(
        NS(finished_recving={"r1"}, failed_recving=set())
    )

    # 2. ActiveKVConnector: pre_forward -> finish_forward emits model_forward
    class FakeActiveConnector:
        def pre_forward(self, *args):
            return None

        def finish_forward(self):
            return None

        def post_forward(self, *args, **kwargs):
            return None

        def no_forward(self):
            return None

    smp._runner(NS(ActiveKVConnector=FakeActiveConnector))
    ac = FakeActiveConnector()
    ac.pre_forward()
    ac.finish_forward()

    # 3. ModelRunner: prepare_inputs, d_sample, sample_tokens, postprocess_sampled
    class FakeRunner:
        def _prepare_inputs_impl(self):
            return None

        def sample(self, hidden_states, input_batch, grammar_output):
            return None

        def sample_tokens(self, grammar_output):
            return None

        def postprocess_sampled(self):
            return None

    smp._model_runner(FakeRunner)
    runner = FakeRunner()
    runner._prepare_inputs_impl()
    runner.sample(None, None, None)
    runner.sample_tokens(None)
    runner.postprocess_sampled()

    # 4. Mooncake V2 Pull hooks
    class FakeEngine:
        def batch_transfer_sync_read(self, h, r, l, length_list):
            return 0

    class FakeV2Recv:
        def __init__(self):
            self.engine = FakeEngine()

        def _process_next_request(self):
            return self.engine.batch_transfer_sync_read("h", [0], [0], [1024, 2048])

        def _get_remote_metadata(self):
            return {}

        def _build_transfer_block_buckets(self):
            return []

        def _submit_transfer_group(self):
            return None

        def _execute_tp_transfer_bucket(self):
            return None

        def _finish_request(self, request_id, request, failed):
            return None

    class FakeV2Worker:
        def start_load_kv(self, metadata):
            return None

        def get_transfer_results(self):
            return (set(), {"r1"})

    class FakeV2Sched:
        def on_new_request(self, request):
            return None

        def update_state_after_alloc(self, request, blocks, n):
            return None

        def build_connector_meta(self, out):
            return None

        def request_finished(self, request, block_ids):
            return (True, {"remote": 1})

        def update_connector_output(self, out):
            return None

    smp._mooncake_v2_worker(
        NS(
            MooncakePullRecvingThread=FakeV2Recv,
            MooncakePullConnectorWorker=FakeV2Worker,
        )
    )
    smp._mooncake_v2_scheduler(NS(MooncakePullConnectorScheduler=FakeV2Sched))

    v2r = FakeV2Recv()
    assert v2r._process_next_request() == 0
    v2r._get_remote_metadata()
    v2r._build_transfer_block_buckets()
    v2r._submit_transfer_group()
    v2r._execute_tp_transfer_bucket()
    v2r._finish_request("r1", None, False)
    v2w = FakeV2Worker()
    v2w.start_load_kv(None)
    v2w.get_transfer_results()
    v2s = FakeV2Sched()
    v2s.on_new_request(NS(request_id="r1"))
    v2s.update_state_after_alloc(NS(request_id="r1"), [], 128)
    v2s.build_connector_meta(None)
    v2s.request_finished(NS(request_id="r1"), [])
    v2s.update_connector_output(None)

    ev_names = {name for name, _, _ in events}
    for expected in (
        "d_local_apc",
        "d_visible",
        "accepted",
        "pre_forward",
        "model_forward",
        "finish_forward",
        "prepare_inputs",
        "d_sample",
        "sample_tokens",
        "postprocess_sampled",
        "v2_task",
        "v2_te_read",
        "v2_meta",
        "v2_buckets",
        "v2_submit_group",
        "v2_te_bucket",
        "v2_publish",
        "v2_worker_start",
        "v2_drain",
        "v2_drained",
        "v2_on_new_request",
        "v2_update_state",
        "v2_build_meta",
        "p_request_finished",
        "v2_update_output",
    ):
        assert expected in ev_names, f"missing observer event {expected}"

    apc = [kw for n, r, kw in events if n == "d_local_apc"][0]
    assert apc["tokens"] == 256
    te = [kw for n, _, kw in events if n == "v2_te_read"][0]
    assert (
        te["rc"] == 0
        and te["segments"] == 2
        and te["bytes"] == 3072
        and te["outcome"] == "ok"
    )
