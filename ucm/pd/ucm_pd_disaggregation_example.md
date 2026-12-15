# P/D 分离部署与压测指南

Prefill（P）计算提示词的 KV 缓存，Decode（D）用它继续生成 token。两种部署都由 proxy 先调用 P、再调用 D，区别在于 **D 从哪里取得 KV**。

| 交接方式 | KV 怎么到 D | proxy 做什么 |
| --- | --- | --- |
| UCM 共享存储 | P 将提示词的 KV 块写入共享缓存。D 按提示词前缀查找并加载可见的块，缺失的部分可能需要重算。 | 将原始请求发给 D，并设置 `do_remote_prefill=true`。 |
| Mooncake 直传（pull） | P 暂时保留待传的 KV 块。D 根据 P 返回的远端引擎和块信息，通过 Mooncake 从 P 拉取所需的 KV。 | 把 P 返回的 `kv_transfer_params` 转交给 D。 |

## 对比 UCM 与 Mooncake

两组使用本仓库的同一版 proxy 和相同的流式请求。先看 proxy 的 TTFT，再看从发出 D 请求到收到首个有效 token 的时间。这两个指标只使用 proxy 的单调时钟，原版 vLLM 和 vLLM Ascend 即可使用。后一个区间包含 D 排队、KV 加载、首次执行以及响应返回。

**UCM 的 KV 交接耗时**由 UCM connector 采集。UCM 模式下，proxy 在单输入、单输出请求的 P 参数里自动设置 `ucm_pd_relay=true`。P 在正常结束 prefill 的 connector 回调入口取一次 Unix 纳秒时间，并通过标准 `kv_transfer_params` 返回。proxy 将这次 P 响应的时间戳转交 D。D 收齐 worker 回报后，取实际加载 KV 的最后一个 worker 声明就绪的时刻，每次成功交接只计一个样本。分层加载取最后一个所需层。跨机测量前后应检查 P 和所有 D worker 的时钟偏差。

如使用自有 proxy，在发给 UCM P 的 `kv_transfer_params` 中同时设置 `do_remote_decode=true` 和 `ucm_pd_relay=true`。发给 D 时设置 `do_remote_prefill=true`，并从本次 P 响应复制 `pd_prefill_done_unix_ns`。重算时使用新 P 响应，批量输入或多输出时省略时间戳。

## 启动 proxy

先确认引擎就绪。下面以一个 P 实例和一个 D 实例为例，在 proxy 主机执行命令，替换为实际的服务地址。

```bash
curl -fsS http://192.0.2.10:8100/health
curl -fsS http://192.0.2.20:8200/health

python ucm/pd/ucm_pd_disaggregation_example.py \
  --host 0.0.0.0 --port 9000 --workers 2 \
  --prefiller-hosts 192.0.2.10 --prefiller-ports 8100 \
  --decoder-hosts 192.0.2.20 --decoder-ports 8200 \
  --ucm-pd
```

Mooncake 直传使用同一命令，去掉 `--ucm-pd`。已有 UCM 部署也可以沿用 `--ucm-config /etc/ucm/pd.yaml` 启用中转。D 的引擎配置决定同步或异步加载。proxy 可以在无共享目录的机器上运行，Prometheus 从各服务的 HTTP 端点抓取指标。

迁移旧启动命令时，删除 `--prefiller-logs`、`--decoder-logs` 及在线 `--timing-*` 参数。使用 `--proxy-log` 可保存 `pd_request_timing` 日志。每条记录按请求 ID 列出 proxy 实际测得的阶段耗时，单位为毫秒。这里的 `kv_status=observed` 表示取得了 proxy 计时；核对 KV 交接耗时请使用 connector 指标或下文的引擎日志。

用一条单输出流式请求检查链路，然后查看 proxy 的计数。示例中将 `served-model` 换成实际服务的模型名。

```bash
curl -N http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"served-model","messages":[{"role":"user","content":"你好"}],"n":1,"stream":true,"max_tokens":8}'
curl -fsS http://127.0.0.1:9000/metrics | grep '^pd_proxy_ttft_seconds_count'
```

## 离线估算 Mooncake 交接窗口

需要分析原版 `MooncakeConnectorV1` 的某轮传输时，在 P 保留 vLLM INFO 日志，在 D 保留 scheduler DEBUG 日志，并校准两台主机的时钟。P 的 `Delaying free of … blocks` 表示保留待传块，D 的 `Finished recving KV transfer` 表示 scheduler 收到完成通知，两者之间可能包含排队和调度时间。日志时间使用 UTC JSON 或带小数的 Unix 秒。测试结束后在能读取这两份文件的机器运行：

```bash
python ucm/pd/ucm_pd_disaggregation_example.py compare-handoff \
  --mooncake-p mooncake-p.log --mooncake-d mooncake-d.log > handoff.csv
```

CSV 包含匹配状态，仅 `observed` 行有耗时。使用多份引擎日志时，每个输入文件传一次。分析含旧 UCM 事件的历史日志时，可追加 `--ucm-p`、`--ucm-d`，同步加载加 `--ucm-sync`。在线 proxy 和日常压测均独立于这个命令。
