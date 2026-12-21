# Cascaded BT-UCB Router

**A zero-dependency Python router that learns which local or cloud arm fits each request while keeping confidential payloads local.**

The package combines a taint gate, prior-anchored discounted LinUCB, Bradley-Terry pair calibration, verified rewards, quota barriers, circuit breakers, atomic state files, and a small JSON-RPC 2.0 stdio server. It runs on Python 3.9+ with the standard library only.

## Architecture

```text
request
   |
   v
+----------+     tainted      +------------------+
| Taint    |----------------->| local arm pin    |
| scanner  |                   | or fail closed  |
+----------+                   +------------------+
   | clean
   v
+------------------+  score  +------------------+  feedback  +---------+
| feature vector   |--------->| LinUCB selector  |<-----------| verifier|
| + quota barrier  |          | + BT calibration |            | reward  |
+------------------+          +------------------+            +---------+
                                      |
                                      v
                              +----------------+
                              | adapter / MCP  |
                              +----------------+
```

## Quickstart

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --no-build-isolation --no-deps -e .
cascaded-router route "draft a short release note"
cascaded-router route --confidential "private customer record"
cascaded-router bench --seed 42
```

The example configuration in `examples/router_config.example.json` uses synthetic arm names. Configure at least one `local: true` arm when confidential traffic is possible.

## Algorithm summary

1. The scanner checks secrets, PII-shaped values, private filesystem paths, and confidentiality labels. A tainted request is pinned to an enabled local arm. With no eligible local arm, the router raises `TaintError`.
2. Clean requests use a ten-dimensional feature vector. Each arm starts from a capability prior and a ridge matrix. Discounted updates retain recent evidence while anchoring toward the prior.
3. LinUCB adds uncertainty exploration, a quota barrier, latency cost, and a Bradley-Terry skill adjustment. Verified rewards only update the model.
4. Repeated low rewards can open a per-arm circuit breaker. State writes use a same-directory temporary file, flush, `fsync`, and atomic replace.
5. Context compaction preserves system prefixes and recent conversational steps. Summary requests disable tool calls and thinking budget, and malformed summaries roll back.

## JSON-RPC tools

`mcp-serve` reads one JSON-RPC request per line and writes one response per line. The advertised tools are `route_query`, `report_outcome`, `compact_context`, and `router_status`.

## FAQ

**Does this call a model by itself?** The router chooses an arm. `OpenAICompatibleAdapter` is an optional stdlib HTTP adapter, while `DeterministicMockAdapter` supports tests and offline demos.

**Is taint detection a complete DLP system?** No. It is a conservative routing guardrail. Add organization-specific patterns and pair it with access controls, encryption, retention controls, and review.

**Can I use a custom feature vector?** Yes. Pass up to ten numeric values in `RouteRequest.features`. Missing values are padded with zero.

**How reproducible is the benchmark?** `bench --seed 42` uses a deterministic random stream and reports a route digest. Replaying the same seed and round count produces the same output.

## License

MIT. Copyright (c) 2026 Zhouyi Xiaoxiao.

## Related Repositories & Author

Created by [Xiaoxiao Zhouyi](https://zhouyixiaoxiao.com/). Related work includes [tana-audit-harness](https://github.com/zhouyi-xiaoxiao/tana-audit-harness), [oss-portfolio-guardian](https://github.com/zhouyi-xiaoxiao/oss-portfolio-guardian), and [research-agent-skills](https://github.com/zhouyi-xiaoxiao/research-agent-skills).
