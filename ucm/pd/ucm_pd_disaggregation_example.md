# P/D 分离部署与压测指南

Prefill（P）计算提示词的 KV 缓存，Decode（D）用它继续生成 token。两种部署都由 proxy 先调用 P、再调用 D，区别在于 **D 从哪里取得 KV**。

| 交接方式 | KV 怎么到 D | proxy 做什么 |
| --- | --- | --- |
| UCM 共享存储 | P 将提示词的 KV 块写入共享缓存。D 按提示词前缀查找并加载可见的块，缺失的部分可能需要重算。 | 将原始请求发给 D，并设置 `do_remote_prefill=true`。 |
| Mooncake 直传（pull） | P 暂时保留待传的 KV 块。D 根据 P 返回的远端引擎和块信息，通过 Mooncake 从 P 拉取所需的 KV。 | 把 P 返回的 `kv_transfer_params` 转交给 D。 |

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

用一条单输出流式请求检查链路，然后查看 proxy 的计数。示例中将 `served-model` 换成实际服务的模型名。

```bash
curl -N http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"served-model","messages":[{"role":"user","content":"你好"}],"n":1,"stream":true,"max_tokens":8}'
curl -fsS http://127.0.0.1:9000/metrics | grep '^pd_proxy_ttft_seconds_count'
```
