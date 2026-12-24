# Cascaded BT-UCB Router

A Python library and command line tool that chooses which model ("arm") should handle a prompt.

- Prompts that are flagged confidential, or that match the built-in secret and personal-data patterns, only ever get an arm you declared `local`. If none is available, the request is refused.
- For everything else the router learns from verified feedback, using discounted LinUCB plus a small Bradley-Terry term for head-to-head comparisons.
- It also runs as a Model Context Protocol (MCP) server.

The router returns a choice; sending the prompt is up to you. It needs Python 3.9 or newer and has no runtime dependencies.

## Install

```bash
git clone https://github.com/zhouyi-xiaoxiao/cascaded-bt-ucb-router
cd cascaded-bt-ucb-router
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

## Command line

```bash
cascaded-router init-config router_config.json
cascaded-router route --config router_config.json --state router-state.json "draft a short release note"
cascaded-router route --config router_config.json --state router-state.json --confidential "customer record"
```

`route` prints a JSON decision. Report how it went and the next `route` uses what was learned, in any process that shares the state file:

```bash
ID=$(cascaded-router route --config router_config.json --state router-state.json "fix this python bug" |
  python -c 'import json, sys; print(json.load(sys.stdin)["decision_id"])')
cascaded-router feedback --config router_config.json --state router-state.json "$ID" --reward 0.2 --verified --latency 3.5
cascaded-router status --config router_config.json --state router-state.json
```

`--verified` says that a test, a tool or a person checked the reward. Without it nothing is learned. The state is saved to the file given with `--state` or, without that option, to `state_path` in the configuration. If neither is set, nothing is remembered. Use `route -` to read the prompt from standard input, which keeps it out of the shell history and the process list.

An arm's `quota` is the number of times it may be chosen. It is counted when `route` returns the arm, and stays used until you refill it:

```bash
cascaded-router refill --config router_config.json --state router-state.json
```

`compact` replaces the older steps of a long message list with a summary you supply. It does not scan the messages for confidential content. The rules are in [docs/COMPACTION_STANDARD.md](docs/COMPACTION_STANDARD.md).

```bash
cascaded-router compact examples/messages.example.json --context-limit 200 --summary "Repot a fern in April with damp mix, loosened roots and two weeks of shade."
```

## Python

```python
from cascaded_bt_ucb import ArmConfig, CascadedBTUCBRouter, FeedbackEvent, RouteRequest, RouterConfig

router = CascadedBTUCBRouter(RouterConfig(
    arms=[ArmConfig("local-small", local=True), ArmConfig("cloud-large", quota=100)],
    state_path="router-state.python.json"))

with router.transaction():  # lock, reload, run, save
    decision = router.route(RouteRequest("summarise this memo"))

# ... send the prompt to decision.arm_id, then check the answer ...

with router.transaction():
    router.report_outcome(FeedbackEvent(decision.decision_id, reward=0.9, latency_s=1.2))
print(router.status()["arms"][decision.arm_id]["pulls"])
```

In Python `FeedbackEvent.verified` defaults to `True`. On the command line and over MCP it defaults to false, because there the caller may be the model that is being judged.

`RouteRequest.features` accepts up to ten numbers of your own, each between -1e6 and 1e6, in place of the built-in features, which are keyword and length checks.

## MCP server

`cascaded-router mcp-serve` speaks MCP over standard input and output. A typical client entry:

```json
{
  "mcpServers": {
    "router": {
      "command": "cascaded-router",
      "args": ["mcp-serve", "--config", "/path/to/router_config.json", "--state", "/path/to/router-state.json"]
    }
  }
}
```

The tools are `route_query`, `report_outcome`, `compact_context` and `router_status`. The server supports protocol revision 2026-07-28 and the older `initialize` handshake (2025-11-25, 2025-06-18, 2025-03-26 and 2024-11-05). It was tested with the official Python client 2.4.1 and the official Node clients 1.32.3 and 2.6.0. To see it answer by hand:

```bash
echo '{"jsonrpc":"2.0","id":1,"method":"server/discover","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}' | cascaded-router mcp-serve
```

## How an arm is chosen

1. **Confidentiality.** The prompt is scanned for private keys, API and bearer tokens, JWTs, email addresses, phone and card numbers, private file paths, labels such as `password:`, and words such as "confidential". A match or an explicit flag leaves only local arms.
2. **Availability.** Disabled arms, arms without quota and arms with an open breaker are dropped. The breaker opens for 30 seconds after 3 verified rewards in a row below 0.25. If nothing is left the call fails; it does not fall back to an arm that was ruled out.
3. **Score.** The highest score wins, where `x` is the feature vector:

```text
score = theta·x + exploration * sqrt(x' A^-1 x)      LinUCB, theta = A^-1 b
      + bt_weight * (mean win probability - 1/2)     Bradley-Terry
      - 0.35 * max(0, 1 - quota_left / 25%)          last quarter of the quota
      - min(0.5, 0.01 * smoothed latency in s)       once a latency was reported
```

A verified reward `r` updates the arm that was used, once per decision:

```text
A <- g*A + (1-g)*l0*I        + x x'
b <- g*b + (1-g)*l0*theta0   + r x
```

`g` is `discount`, `l0` is `prior_strength` and `theta0` is the arm's `capability_prior`. The middle terms put back what the discount takes from the prior, so old evidence fades and the prior does not. An arm without a `capability_prior` starts at an expected reward of 0.5. Only the arm that was used is discounted, so an unused arm that has improved is noticed only once the others drop below its score.

If you gave the same prompt to a second arm, pass `comparator_arm` and `comparator_reward` as well. The comparisons are fitted with a Bradley-Terry model, `P(i beats j) = 1 / (1 + exp(s_j - s_i))`, by maximum likelihood with a ridge penalty `bt_ridge / 2 * sum(s^2)`. Old comparisons are discounted by `g` too. With no comparisons the term is zero.

## Benchmark

```bash
cascaded-router bench --format markdown
```

Cumulative regret over 2000 rounds, mean and 95% interval over 20 seeds. Lower is better, 0 is perfect.

| Policy | Stationary | Changing |
| --- | --- | --- |
| router, default settings | 16.0 [14.1, 17.8] | 37.7 [33.0, 42.4] |
| router, 0.1.0 settings | 60.4 [54.8, 66.0] | 65.8 [61.0, 70.7] |
| LinUCB without discount | 13.4 [12.4, 14.4] | 69.8 [64.5, 75.2] |
| epsilon-greedy | 22.4 [20.7, 24.0] | 88.0 [80.6, 95.4] |
| random arm | 178.2 [163.0, 193.4] | 178.0 [163.3, 192.7] |
| best single arm in hindsight | 56.6 [46.4, 66.7] | 101.3 [88.1, 114.5] |

Five arms have hidden linear reward functions of ten features. In the changing scenario the arms swap functions after round 1000. Every learner starts from the same estimate and sees the same requests and noise.

- If nothing changes, plain LinUCB is better: the router's regret is higher by 2.6 [1.4, 3.7]. Forgetting has a cost.
- If the arms change, which is the case forgetting is meant for, the router's regret is lower than plain LinUCB's by 32.2 [24.3, 40.1]. The epsilon-greedy baseline does not forget either.
- "0.1.0 settings" are `exploration=1.25, discount=0.97` run on the current code.
- The defaults (`exploration=0.2, discount=0.99`) and the baselines' settings were picked on seeds 1000 to 1005, not on the seeds in the table. `cascaded-router bench --sweep` repeats that search. It tried 15 discounted router settings, 5 for plain LinUCB and 4 for epsilon-greedy.

This is a synthetic test of the learning rule. The rewards really are linear, and no language model is involved. Capability priors, quota, latency, the breaker and the Bradley-Terry term are not part of it. The full output is in [docs/benchmark.json](docs/benchmark.json); CI reruns it and compares the output.

## State file

The state file contains feature vectors, rewards, counters and decision ids, never prompt text. It is replaced atomically, readable only by its owner, and guarded by a `.lock` file next to it. The newest 1000 decisions can receive feedback (`max_decisions`).

The file is checked every time it is read. It is an error, and the file is left untouched, if it is not valid JSON, a field it needs is missing or has the wrong type, a count, quota or latency is negative, or it comes from a newer release.

Files from 0.1.0 are converted when read and replaced at the next save. 0.1.0 does not understand the converted file: it gives every arm its full quota again and then overwrites the file, without an error. Copy the old file before the first run if you may want to go back.

## Limits

- The scan is a set of regular expressions, not a data loss prevention system. It misses things. Use `--confidential` when you know.
- `local` is your declaration. The router does not check where an arm runs.
- Feedback is only as good as the check behind it.

## License

MIT. Copyright (c) 2026 Zhouyi Xiaoxiao. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

Created by [Xiaoxiao Zhouyi](https://zhouyixiaoxiao.com/). Related work: [tana-audit-harness](https://github.com/zhouyi-xiaoxiao/tana-audit-harness), [oss-portfolio-guardian](https://github.com/zhouyi-xiaoxiao/oss-portfolio-guardian), [research-agent-skills](https://github.com/zhouyi-xiaoxiao/research-agent-skills).
