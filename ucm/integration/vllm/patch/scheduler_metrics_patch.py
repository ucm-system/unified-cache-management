import inspect
import os
import sys
import time
from contextvars import ContextVar
from functools import wraps
from typing import Any

from ucm.integration.vllm.patch.utils import when_imported
from ucm.integration.vllm.pd_handoff_metrics import pd_event, trace_context
from ucm.logger import init_logger

logger = init_logger(__name__)


def patch_recompute_scheduler_cls(scheduler_cls: type) -> None:
    original_make_stats = scheduler_cls.make_stats
    if getattr(original_make_stats, "_ucm_collects_scheduler_kv_stats", False):
        return

    @wraps(original_make_stats)
    def make_stats(
        self: Any,
        spec_decoding_stats: Any = None,
        kv_connector_stats: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if kv_connector_stats is None:
            kv_connector_stats = _scheduler_kv_connector_stats(self)
        return original_make_stats(
            self,
            spec_decoding_stats,
            kv_connector_stats,
            *args,
            **kwargs,
        )

    make_stats._ucm_collects_scheduler_kv_stats = True
    scheduler_cls.make_stats = make_stats


def _scheduler_kv_connector_stats(scheduler: Any) -> Any:
    connector = getattr(scheduler, "connector", None)
    if connector is None:
        return None
    get_stats = getattr(connector, "get_kv_connector_stats", None)
    if not callable(get_stats):
        return None
    stats = get_stats()
    if stats is None:
        return None
    is_empty = getattr(stats, "is_empty", None)
    if callable(is_empty) and is_empty():
        return None
    return stats


@when_imported("vllm_ascend.core.recompute_scheduler")
def patch_recompute_scheduler(mod: Any) -> None:
    # The older release lines need this stats backport. Importing this file
    # for PD observation must not change how make_stats is called.
    from ucm.integration.vllm.patch.apply_patch import (
        get_vllm_version,
        pd_trace_supported,
    )

    if pd_trace_supported(get_vllm_version() or ""):
        return
    logger.debug(f"Patched {mod} called")
    patch_recompute_scheduler_cls(mod.RecomputeScheduler)


def _observe(cls, name, after, *, before=None, requires=()):
    """Wrap the resolved implementation once. Observers never retry the call."""
    original = getattr(cls, name, None)
    if getattr(original, "_ucm_pd_observed", False):
        return
    try:
        signature = inspect.signature(original)
        params = signature.parameters
        if not all(key in params for key in requires):
            raise ValueError("signature mismatch")
    except (ValueError, TypeError):
        logger.warning("Skip PD observation for %s.%s: incompatible method", cls, name)
        return

    @wraps(original)
    def observed(self, *args, **kwargs):
        if before:
            try:
                before(self, args, kwargs)
            except Exception:
                pd_event("observer_error", method=name)
        start = time.monotonic_ns()
        result = original(self, *args, **kwargs)
        end = time.monotonic_ns()
        try:
            # Most calls are positional. Only bind named arguments when needed.
            values = args
            if not args and kwargs:
                values = signature.bind(self, **kwargs).args[1:]
            after(self, values, kwargs, result, start, end)
        except Exception:
            pd_event("observer_error", method=name)
        return result

    observed._ucm_pd_observed = True
    setattr(cls, name, observed)
    logger.info("UCM PD observing %s.%s", cls.__name__, name)


def _begin_step(self, args, kwargs):
    trace_context.step = getattr(trace_context, "step", 0) + 1
    config = getattr(self, "parallel_config", None)
    if config is None:
        config = getattr(getattr(self, "vllm_config", None), "parallel_config", None)
    trace_context.dp_rank = getattr(config, "data_parallel_rank", None)
    trace_context.rank = getattr(self, "rank", None)


def _span(name):
    def record(self, args, kwargs, result, start, end):
        pd_event(name, mono_ns=start, end_ns=end)

    return record


def _request_event(request, args, kwargs, result, start, end):
    event = request.events[-1]
    if event.type.name in ("QUEUED", "SCHEDULED", "PREEMPTED"):
        native = round(event.timestamp * 1e9)
        pd_event(
            event.type.name.lower(),
            request.request_id,
            mono_ns=native if event.type.name == "QUEUED" else start,
            native_ns=native,
        )


def _allocate(self, args, kwargs, result, start, end):
    if kwargs.get("delay_cache_blocks"):
        pd_event(
            "allocation",
            args[0].request_id,
            mono_ns=start,
            end_ns=end,
            outcome="retry" if result is None else "ok",
        )


def _lookup(self, args, kwargs, result, start, end):
    count, asynchronous = result
    pd_event(
        "lookup",
        args[0].request_id,
        mono_ns=start,
        end_ns=end,
        tokens=count,
        asynchronous=asynchronous,
    )


def _metadata(event, metadata, stamp, expected=None):
    if metadata is None:
        return
    for rid, task in getattr(metadata, "requests", {}).items():
        pd_event(
            event,
            rid,
            mono_ns=stamp,
            stage="pull",
            remote_request_id=task.remote_request_id,
            expected_ranks=expected,
        )
    for rid, task in getattr(metadata, "request_meta", {}).items():
        if getattr(task, "load_keys", None):
            pd_event(
                event,
                rid,
                mono_ns=stamp,
                stage=getattr(task, "pd_stage", "") or "load",
                expected_ranks=expected,
            )


def _dispatch(self, args, kwargs, result, start, end):
    scheduler = getattr(self, "connector_scheduler", None)
    config = getattr(scheduler, "vllm_config", None) or getattr(
        self, "_vllm_config", None
    )
    parallel = getattr(config, "parallel_config", None)
    expected = None
    if parallel is not None:
        expected = (
            parallel.tensor_parallel_size
            * parallel.pipeline_parallel_size
            * getattr(parallel, "prefill_context_parallel_size", 1)
        )
    _metadata("dispatch", result, end, expected)


def _worker_start(self, args, kwargs, result, start, end):
    inner = getattr(self, "connector", self)
    _metadata("worker_start", inner._connector_metadata, start)


def _report(self, args, kwargs, result, start, end):
    if result is None:
        return
    pd_event(
        "post_forward",
        mono_ns=start,
        end_ns=end,
        deferred=kwargs.get("defer_finalize", args[1] if len(args) > 1 else False),
    )
    meta = getattr(result, "kv_connector_worker_meta", None)
    for rid in getattr(meta, "pd_prefix_done", {}):
        pd_event("worker_report", rid, mono_ns=end, stage="prefix")
    for rid in result.finished_recving or ():
        failed = rid in (getattr(result, "failed_recving", None) or ())
        pd_event(
            "worker_report",
            rid,
            mono_ns=end,
            stage="final",
            outcome="failed" if failed else "ok",
        )


def _visible_before(self, args, kwargs):
    if not args:
        return
    for rid in getattr(args[0], "finished_recving", None) or ():
        pd_event("d_visible", rid)


def _local_apc(self, args, kwargs, result, start, end):
    req = args[0] if args else kwargs.get("request")
    rid = getattr(req, "request_id", None)
    tokens = None
    if isinstance(result, tuple) and len(result) > 1 and isinstance(result[1], int):
        tokens = result[1]
    elif isinstance(result, int):
        tokens = result
    pd_event("d_local_apc", rid, mono_ns=start, end_ns=end, tokens=tokens)


def _accepted(self, args, kwargs, result, start, end):
    for rid in args[0].finished_recving or ():
        if rid in self.finished_recving_kv_req_ids:
            failed = rid in (getattr(args[0], "failed_recving", None) or ())
            pd_event("accepted", rid, mono_ns=end, outcome="failed" if failed else "ok")


def _resume(self, args, kwargs, result, start, end):
    pd_event("resume", args[0].request_id, mono_ns=start, end_ns=end)


def _schedule(self, args, kwargs, result, start, end):
    pd_event(
        "schedule", mono_ns=start, end_ns=end, tokens=result.total_num_scheduled_tokens
    )
    for rid, n in result.num_scheduled_tokens.items():
        pd_event("chunk", rid, mono_ns=end, tokens=n)


def _execute(self, args, kwargs, result, start, end):
    output = args[0]
    pd_event(
        "execute_model",
        mono_ns=start,
        end_ns=end,
        tokens=output.total_num_scheduled_tokens,
    )
    for rid, n in output.num_scheduled_tokens.items():
        pd_event(
            "model_batch",
            rid,
            mono_ns=start,
            end_ns=end,
            tokens=n,
            batch_tokens=output.total_num_scheduled_tokens,
        )


def _first_outputs(outputs, event, stamp, **fields):
    for output in outputs:
        # RequestStats is attached to the first generated output in vLLM V1.
        if output.new_token_ids and output.prefill_stats is not None:
            pd_event(event, output.request_id, mono_ns=stamp, **fields)


def _update(self, args, kwargs, result, start, end):
    pd_event("consume_output", mono_ns=start, end_ns=end)
    for batch in result.values():
        _first_outputs(batch.outputs, "core_first", round(batch.timestamp * 1e9))


def _frontend(self, args, kwargs, result, start, end):
    _first_outputs(args[0], "frontend_output", start, end_ns=end)


def _inputs(self, args, kwargs, result, start, end):
    pd_event("process_inputs", result.request_id, mono_ns=start, end_ns=end)


def _chat_frontend(mod):
    cls = mod.OpenAIServingChat
    create, render = cls._create_chat_completion, cls.render_chat_request
    if getattr(create, "_ucm_pd_observed", False):
        return
    if not inspect.iscoroutinefunction(create) or not inspect.iscoroutinefunction(
        render
    ):
        logger.warning("Skip PD chat observation: incompatible serving methods")
        return
    # The raw HTTP request and renderer run in the same coroutine. Never
    # share IDs between overlapping requests on the same event loop thread.
    current = ContextVar("ucm_pd_chat", default=None)

    @wraps(create)
    async def receive(self, *args, **kwargs):
        raw = args[1] if len(args) > 1 else kwargs.get("raw_request")
        rid = getattr(raw, "headers", {}).get("X-Request-Id")
        token = current.set(rid)
        try:
            if rid:
                pd_event("frontend_in", rid)
            return await create(self, *args, **kwargs)
        finally:
            current.reset(token)

    @wraps(render)
    async def preprocess(self, *args, **kwargs):
        start = time.monotonic_ns()
        result = await render(self, *args, **kwargs)
        if current.get():
            pd_event(
                "chat_preprocess",
                current.get(),
                mono_ns=start,
                end_ns=time.monotonic_ns(),
            )
        return result

    receive._ucm_pd_observed = True
    cls._create_chat_completion = receive
    cls.render_chat_request = preprocess


def _input_ids(mod):
    cls = mod.InputProcessor
    _observe(cls, "process_inputs", _inputs)
    original = cls.assign_request_id
    if getattr(original, "_ucm_pd_observed", False):
        return
    if not isinstance(
        inspect.getattr_static(cls, "assign_request_id"), staticmethod
    ) or list(inspect.signature(original).parameters) != ["request"]:
        logger.warning("Skip PD request ID observation: incompatible signature")
        return

    @wraps(original)
    def assigned(request):
        result = original(request)
        pd_event(
            "input_ready",
            getattr(request, "request_id", None),
            external_request_id=getattr(request, "external_req_id", None),
        )
        return result

    assigned._ucm_pd_observed = True
    cls.assign_request_id = staticmethod(assigned)


def _engine_step(self, args, kwargs, result, start, end):
    pd_event("engine_step", mono_ns=start, end_ns=end, executed=bool(result))


class _ObservedReader:
    """Delegate only this receiving thread's TE calls, leaving global_te intact."""

    def __init__(self, engine):
        self._engine = engine

    def __getattr__(self, name):
        return getattr(self._engine, name)

    def batch_transfer_sync_read(self, *args, **kwargs):
        task = getattr(trace_context, "pull", None)
        if task is None:
            return self._engine.batch_transfer_sync_read(*args, **kwargs)
        task["read_begin_ns"] = time.monotonic_ns()
        try:
            rc = self._engine.batch_transfer_sync_read(*args, **kwargs)
        finally:
            task["read_end_ns"] = time.monotonic_ns()
        try:
            lengths = args[3] if len(args) > 3 else kwargs["length_list"]
            task.update(rc=rc, segments=len(lengths), submitted_bytes=sum(lengths))
            if rc >= 0:
                task.update(bytes=task["submitted_bytes"], outcome="ok")
            else:
                task["outcome"] = "error"
        except Exception:
            task["outcome"] = "unknown"
        return rc


def _receiver(self, args, kwargs, result, start, end):
    if not callable(getattr(self.engine, "batch_transfer_sync_read", None)):
        logger.warning("PD trace: TE sync read unavailable")
        return
    self.engine = _ObservedReader(self.engine)
    # Queue entries are private Python dicts, handed to the peer executor
    # unchanged. The diagnostic key is never part of the network protocol.
    put = self.request_queue.put
    rank = getattr(trace_context, "dp_rank", None)

    @wraps(put)
    def enqueue(item, *args, **kwargs):
        if isinstance(item, dict):
            item["_ucm_enqueue_ns"] = time.monotonic_ns()
            item["_ucm_dp"] = getattr(trace_context, "dp_rank", rank)
            item["_ucm_step"] = getattr(trace_context, "step", None)
        return put(item, *args, **kwargs)

    self.request_queue.put = enqueue


def _dequeue(self, args, kwargs):
    meta = args[0] if args else kwargs["request_data"]
    meta["_ucm_dequeue_ns"] = time.monotonic_ns()


def _begin_pull(self, args, kwargs):
    meta = args[0] if args else kwargs["req_meta"]
    now = time.monotonic_ns()
    trace_context.pull = dict(
        request_id=meta["request_id"],
        remote_request_id=meta["remote_request_id"],
        task_id=now,
        mono_ns=meta.get("_ucm_enqueue_ns", now),
        dequeue_ns=meta.get("_ucm_dequeue_ns"),
        task_start_ns=now,
        peer_port=meta.get("remote_handshake_port"),
        rank=self.tp_rank,
        dp_rank=meta.get("_ucm_dp"),
        step_id=meta.get("_ucm_step"),
        outcome="error" if any(meta["local_block_ids"]) else "skipped",
    )


def _pull_span(name):
    def record(self, args, kwargs, result, start, end):
        task = getattr(trace_context, "pull", None)
        if task is not None:
            task[name + "_begin_ns"] = start
            task[name + "_end_ns"] = end

    return record


def _finish_pull(self, args, kwargs, result, start, end):
    task = trace_context.pull
    trace_context.pull = None
    pd_event("mc_pull", **task, end_ns=end)


def _task_done(self, args, kwargs, result, start, end):
    if getattr(trace_context, "pull", None) is not None:
        trace_context.pull.update(marked_ns=end, final_task=result)


def _marked(self, args, kwargs, result, start, end):
    if getattr(trace_context, "pull", None) is not None:
        trace_context.pull["marked_ns"] = end
        pd_event("mc_marked", args[0], mono_ns=end)


def _poll_finished(self, args, kwargs, result, start, end):
    for rid in result[1] or ():
        pd_event("mc_polled", rid, mono_ns=end)


def _req_span(name):
    def record(self, args, kwargs, result, start, end):
        req = args[0] if args else kwargs.get("request")
        rid = req if isinstance(req, str) else getattr(req, "request_id", None)
        pd_event(name, rid, mono_ns=start, end_ns=end)

    return record


def _p_request_finished(self, args, kwargs, result, start, end):
    req = args[0] if args else kwargs.get("request")
    rid = getattr(req, "request_id", None)
    delay_free = (
        bool(result[0]) if isinstance(result, tuple) and len(result) > 0 else None
    )
    has_params = (
        bool(result[1]) if isinstance(result, tuple) and len(result) > 1 else None
    )
    pd_event(
        "p_request_finished",
        rid,
        mono_ns=start,
        end_ns=end,
        delay_free=delay_free,
        has_params=has_params,
    )


def _mooncake(mod):
    recv = mod.KVCacheRecvingThread
    _observe(recv, "__init__", _receiver, requires=("engine",))
    _observe(
        recv,
        "_submit_request",
        _span("mc_submit"),
        before=_dequeue,
        requires=("request_data",),
    )
    _observe(
        recv,
        "_handle_request",
        _finish_pull,
        before=_begin_pull,
        requires=("req_meta",),
    )
    for method in ("_transfer_kv_cache_all_groups", "_transfer_kv_cache"):
        if hasattr(recv, method):
            _observe(recv, method, _pull_span("prepare"))
    _observe(recv, "_get_remote_metadata", _pull_span("metadata"))
    _observe(recv, "_mark_request_task_done", _task_done)
    _observe(recv, "_send_done_recv_signal", _pull_span("notify"))
    for method in (
        "reformat_kv_cache",
        "reformat_kv_cache_with_fused_op",
        "_reformat_pending_kv_caches",
    ):
        if hasattr(recv, method):
            _observe(recv, method, _span("mc_reformat"))
    _observe(mod.KVCacheTaskTracker, "update_done_task_count", _marked)
    _observe(mod.MooncakeConnectorWorker, "get_finished", _poll_finished)
    if hasattr(mod.MooncakeConnectorWorker, "start_load_kv"):
        _observe(
            mod.MooncakeConnectorWorker,
            "start_load_kv",
            _span("mc_worker_enqueue"),
        )
    connector_cls = mod.MooncakeConnector
    _connector(connector_cls)
    if hasattr(connector_cls, "update_state_after_alloc"):
        _observe(
            connector_cls,
            "update_state_after_alloc",
            _req_span("mc_update_state"),
        )
    if hasattr(connector_cls, "get_finished"):
        _observe(connector_cls, "get_finished", _span("mc_get_finished"))
    for method in ("request_finished_all_groups", "request_finished"):
        if hasattr(connector_cls, method):
            _observe(connector_cls, method, _p_request_finished)


class _ObservedV2Reader:
    """Wrap V2 MooncakePullRecvingThread's TE sync read without touching global_te."""

    def __init__(self, engine):
        self._engine = engine

    def __getattr__(self, name):
        return getattr(self._engine, name)

    def batch_transfer_sync_read(self, *args, **kwargs):
        start = time.monotonic_ns()
        rc = None
        try:
            rc = self._engine.batch_transfer_sync_read(*args, **kwargs)
            return rc
        finally:
            end = time.monotonic_ns()
            fields = {"rc": rc}
            try:
                lengths = args[3] if len(args) > 3 else kwargs.get("length_list")
                if lengths is not None:
                    submitted = sum(lengths)
                    fields.update(
                        segments=len(lengths),
                        submitted_bytes=submitted,
                        bytes=submitted if rc is not None and rc >= 0 else 0,
                    )
                fields["outcome"] = "ok" if rc is not None and rc >= 0 else "error"
            except Exception:
                fields["outcome"] = "unknown"
            pd_event("v2_te_read", mono_ns=start, end_ns=end, **fields)


def _v2_receiver_init(self, args, kwargs, result, start, end):
    engine = getattr(self, "engine", None)
    if engine is not None and callable(
        getattr(engine, "batch_transfer_sync_read", None)
    ):
        if not isinstance(engine, _ObservedV2Reader):
            self.engine = _ObservedV2Reader(engine)


def _v2_publish(self, args, kwargs, result, start, end):
    rid = args[0] if args else kwargs.get("request_id")
    failed = args[2] if len(args) > 2 else kwargs.get("failed")
    pd_event(
        "v2_publish",
        rid,
        mono_ns=end,
        outcome="error" if failed else "ok",
    )


def _v2_drain(self, args, kwargs, result, start, end):
    pd_event("v2_drain", mono_ns=start, end_ns=end)
    if isinstance(result, tuple) and len(result) > 1:
        for rid in result[1] or ():
            pd_event("v2_drained", rid, mono_ns=end)


def _mooncake_v2_connector(mod):
    cls = getattr(mod, "MooncakeBaseConnector", None)
    if cls is None:
        return
    _connector(cls)
    if hasattr(cls, "update_state_after_alloc"):
        _observe(cls, "update_state_after_alloc", _req_span("v2_update_state"))
    for method in ("request_finished_all_groups", "request_finished"):
        if hasattr(cls, method):
            _observe(cls, method, _p_request_finished)


def _mooncake_v2_scheduler(mod):
    cls = getattr(mod, "MooncakePullConnectorScheduler", None)
    if cls is None:
        return
    if hasattr(cls, "on_new_request"):
        _observe(cls, "on_new_request", _req_span("v2_on_new_request"))
    if hasattr(cls, "update_state_after_alloc"):
        _observe(cls, "update_state_after_alloc", _req_span("v2_update_state"))
    if hasattr(cls, "build_connector_meta"):
        _observe(cls, "build_connector_meta", _span("v2_build_meta"))
    if hasattr(cls, "request_finished"):
        _observe(cls, "request_finished", _p_request_finished)
    if hasattr(cls, "update_connector_output"):
        _observe(cls, "update_connector_output", _span("v2_update_output"))


def _mooncake_v2_worker(mod):
    recv = getattr(mod, "MooncakePullRecvingThread", None)
    if recv is not None:
        _observe(recv, "__init__", _v2_receiver_init)
        for method in ("_process_next_request", "_process_next_batch"):
            if hasattr(recv, method):
                _observe(recv, method, _span("v2_task"))
        if hasattr(recv, "_get_remote_metadata"):
            _observe(recv, "_get_remote_metadata", _span("v2_meta"))
        if hasattr(recv, "_build_transfer_block_buckets"):
            _observe(recv, "_build_transfer_block_buckets", _span("v2_buckets"))
        if hasattr(recv, "_submit_transfer_group"):
            _observe(recv, "_submit_transfer_group", _span("v2_submit_group"))
        if hasattr(recv, "_execute_tp_transfer_bucket"):
            _observe(recv, "_execute_tp_transfer_bucket", _span("v2_te_bucket"))
        if hasattr(recv, "_finish_request"):
            _observe(recv, "_finish_request", _v2_publish)
    worker = getattr(mod, "MooncakePullConnectorWorker", None)
    if worker is not None:
        if hasattr(worker, "start_load_kv"):
            _observe(worker, "start_load_kv", _span("v2_worker_start"))
        if hasattr(worker, "get_transfer_results"):
            _observe(worker, "get_transfer_results", _v2_drain)


def _connector(cls):
    _observe(cls, "get_num_new_matched_tokens", _lookup)
    _observe(cls, "build_connector_meta", _dispatch)
    _observe(cls, "start_load_kv", _worker_start)
    _observe(cls, "get_transfer_results", _span("poll_results"))


def _scheduler(mod):
    cls = mod.Scheduler
    _observe(cls, "schedule", _schedule)
    if hasattr(cls, "_get_local_prefix_cache_hit"):
        _observe(cls, "_get_local_prefix_cache_hit", _local_apc)
    _observe(cls, "_update_from_kv_xfer_finished", _accepted, before=_visible_before)
    _observe(cls, "_update_waiting_for_remote_kv", _resume)
    _observe(cls, "update_from_output", _update)


def _core(mod):
    _observe(
        mod.EngineCoreProc, "_process_engine_step", _engine_step, before=_begin_step
    )
    _observe(mod.EngineCore, "execute_dummy_batch", _span("dummy_batch"))
    _observe(mod.DPEngineCoreProc, "_has_global_unfinished_reqs", _span("dp_sync"))


def _worker(mod):
    _observe(mod.NPUWorker, "execute_model", _execute, before=_begin_step)
    _observe(mod.NPUWorker, "execute_dummy_batch", _span("worker_dummy_batch"))


def _moe_load(mod, layer):
    """Observe the global Top-K once, after DP then PCP AllGather on A2."""
    import numpy as np

    def record(self, args, kwargs, result, start, end):
        cfg = self.moe_config
        if cfg.pcp_rank or f".layers.{layer}." not in f".{self.layer_name}.":
            return
        ids = result[1]
        ctx = mod._EXTRA_CTX
        config = self._vllm_config
        if (
            (cfg.dp_size, cfg.pcp_size, cfg.tp_size, cfg.ep_size) != (2, 4, 1, 8)
            or (cfg.num_experts, cfg.num_local_experts) != (384, 48)
            or not self._use_v2_model_runner
            or not config.model_config.enforce_eager
            or config.model_config.runner_type == "draft"
            or ctx.in_profile_run
            or cfg.is_sequence_parallel
            or config.parallel_config.enable_eplb
            or self.expert_placement_strategy != "linear"
            or self.mix_placement
            or mod.get_ascend_config().enable_force_eplb
            or not isinstance(ctx.moe_comm_method, mod.AllGatherCommImpl)
            or tuple(ids.shape) != (8192, 6)
        ):
            return
        rows = mod.get_forward_context().dp_metadata.num_tokens_across_dp_cpu.tolist()
        # The longest replica owns the observation, including when DP0 is idle.
        if (
            len(rows) != 2
            or min(rows) < 0
            or max(rows) != 1024
            or cfg.dp_rank != rows.index(1024)
            or ctx.moe_comm_method.prepare_finalize.num_tokens != 1024
        ):
            return
        # Diagnostic only. One device readback per selected full step, no
        # collective. Keep the original dummy rows separate from DP padding.
        routes = ids.detach().cpu().numpy().reshape(4, 2, 1024, 6)
        if routes.min() < 0 or routes.max() >= 384:
            raise ValueError("invalid MoE expert id")
        short = 1 - cfg.dp_rank
        extra = routes[:, short, rows[short] :]
        counts = np.bincount(routes.ravel(), minlength=384)
        pad = np.bincount(extra.ravel(), minlength=384)
        loads = counts.reshape(8, 48).sum(axis=1)
        pad_loads = pad.reshape(8, 48).sum(axis=1)
        peak = loads.argmax()
        pd_event(
            "moe_load",
            mono_ns=end,
            layer=layer,
            dp0_rows=rows[0],
            dp1_rows=rows[1],
            pad_rows=extra.size // 6,
            peak_ep=int(peak),
            peak_load=int(loads[peak]),
            peak_pad=int(pad_loads[peak]),
            peak_to_mean=float(loads[peak] / loads.mean()),
            peak_without_pad=int((loads - pad_loads).max()),
            # PD trace fields are scalar. Index within each string is expert ID.
            expert_counts=",".join(map(str, counts.tolist())),
            pad_counts=",".join(map(str, pad.tolist())),
        )

    _observe(
        mod.AscendRoutedExperts,
        "_select_experts",
        record,
        requires=("router_logits", "enable_force_load_balance"),
    )


def _pre_forward(self, args, kwargs, result, start, end):
    pd_event("pre_forward", mono_ns=start, end_ns=end)
    trace_context.model_fwd_start = end


def _finish_forward(self, args, kwargs, result, start, end):
    fwd_start = getattr(trace_context, "model_fwd_start", None)
    trace_context.model_fwd_start = None
    if fwd_start is not None:
        pd_event("model_forward", mono_ns=fwd_start, end_ns=start)
    pd_event("finish_forward", mono_ns=start, end_ns=end)


def _no_forward(self, args, kwargs, result, start, end):
    trace_context.model_fwd_start = None
    pd_event("no_forward", mono_ns=start, end_ns=end)


def _runner(mod):
    cls = mod.ActiveKVConnector
    _observe(cls, "pre_forward", _pre_forward)
    if hasattr(cls, "finish_forward"):
        _observe(cls, "finish_forward", _finish_forward)
    _observe(cls, "post_forward", _report)
    _observe(cls, "no_forward", _no_forward)
    if hasattr(cls, "finalize_step"):
        _observe(cls, "finalize_step", _span("finalize_step"))


def _model_runner(cls):
    if hasattr(cls, "_prepare_inputs_impl"):
        _observe(cls, "_prepare_inputs_impl", _span("prepare_inputs"))
    elif hasattr(cls, "prepare_inputs"):
        _observe(cls, "prepare_inputs", _span("prepare_inputs"))
    if hasattr(cls, "sample"):
        _observe(cls, "sample", _span("d_sample"))
    if hasattr(cls, "sample_tokens"):
        _observe(cls, "sample_tokens", _span("sample_tokens"))
    if hasattr(cls, "postprocess_sampled"):
        _observe(cls, "postprocess_sampled", _span("postprocess_sampled"))


def install_pd_observers():
    """Register after existing patches, including for modules loaded during boot."""
    hooks = {
        "vllm.v1.request": lambda m: _observe(
            m.Request, "record_event", _request_event
        ),
        "vllm.v1.engine.input_processor": _input_ids,
        "vllm.entrypoints.openai.chat_completion.serving": _chat_frontend,
        "vllm.v1.engine.output_processor": lambda m: _observe(
            m.OutputProcessor, "process_outputs", _frontend
        ),
        "vllm.v1.core.kv_cache_manager": lambda m: _observe(
            m.KVCacheManager, "allocate_slots", _allocate
        ),
        "vllm.v1.core.sched.scheduler": _scheduler,
        "vllm.v1.engine.core": _core,
        "vllm.v1.worker.gpu.kv_connector": _runner,
        "vllm.v1.worker.gpu.model_runner": lambda m: _model_runner(m.GPUModelRunner),
        "vllm_ascend.worker.v2.model_runner": lambda m: _model_runner(m.NPUModelRunner),
        "vllm_ascend.worker.worker": _worker,
        "vllm_ascend.core.recompute_scheduler": lambda m: _observe(
            m.RecomputeScheduler, "schedule", _schedule
        ),
        "vllm_ascend.patch.platform.patch_balance_schedule": lambda m: _observe(
            m.BalanceScheduler, "schedule", _schedule
        ),
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector": _mooncake,
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector": _mooncake,
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector": (
            _mooncake_v2_connector
        ),
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler": (
            _mooncake_v2_scheduler
        ),
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker": (
            _mooncake_v2_worker
        ),
        "ucm.integration.vllm.ucm_connector": lambda m: _connector(m.UCMConnector),
    }
    layer = os.getenv("UCM_PD_MOE_LAYER")
    if layer is not None:
        from ucm.integration.vllm.patch.apply_patch import get_vllm_ascend_version

        if get_vllm_ascend_version() == "0.32.0" and layer in map(str, range(40)):
            hooks["vllm_ascend.ops.fused_moe.routed_experts"] = lambda m: _moe_load(
                m, int(layer)
            )
        else:
            logger.warning(
                "Skipping UCM_PD_MOE_LAYER=%r: expected Ascend 0.32.0 and layer 0-39",
                layer,
            )
    for module, hook in hooks.items():

        def install(mod, callback=hook):
            try:
                callback(mod)
                logger.info(
                    "UCM PD trace loaded %s from %s",
                    mod.__name__,
                    getattr(mod, "__file__", None),
                )
            except Exception as exc:
                logger.warning(
                    "Skipping incompatible PD observation for %s: %s", mod, exc
                )

        if module in sys.modules:
            install(sys.modules[module])
        else:
            when_imported(module)(install)
