# Changelog

## 0.2.1 (2026-12-24)

### Fixed

- A state file with a negative `quota_used` was accepted, which gave the arm more calls than its quota. Negative counts, quotas and latencies are now errors, and so are flags that are not true or false and numbers stored as text. The file is left alone.
- State files from 0.1.0 list decisions by id, not by age, so a converted file with more than `max_decisions` of them could drop recent decisions and keep older ones. The newest are now kept, and the limit also applies when a file is read.
- The README said nothing is remembered without `--state`. `state_path` in the configuration also saves the state; `--state` overrides it.

The file format has not changed: 0.2.0 and 0.2.1 read each other's files. 0.1.0 does not understand them and overwrites them without an error, so copy a 0.1.0 file before the first run if you may want to go back.

## 0.2.0 (2026-12-24)

Version 0.1.0 described learning, an MCP server and a benchmark that did not work as described. This release fixes them.

### Fixed

- Discounted updates kept shrinking the prior until nothing was left of it. The prior now keeps its full weight.
- The "Bradley-Terry calibration" added and subtracted a tenth of a reward difference. It is now a Bradley-Terry model fitted to paired comparisons.
- Latency was never recorded, so its penalty was the same for every arm. It is now learned from `latency_s`.
- Quota was only charged when verified feedback arrived. It is now charged when an arm is chosen.
- With no arm available, the router fell back to arms with an open breaker or no quota. It now raises `NoAvailableArmError`, or `TaintError` for confidential requests.
- One decision could be reported, and learned from, many times. It now counts once.
- Decisions and comparisons were kept forever. Both are now bounded.
- The breaker counted all low rewards ever seen. It now needs consecutive ones.
- The command line ignored configuration files and remembered nothing.
- `"local": "false"` in a configuration was read as true. Wrong types and unknown keys are now errors.
- A damaged state file was silently replaced by an empty one. It is now an error and is left alone.
- MCP clients could not connect: the protocol version was wrong, tools had no `inputSchema`, and notifications were answered.
- The benchmark scored arms by whether their name began with "local". It now measures regret against a known best arm.
- Compaction could duplicate system messages, ignored its token cap and could return a longer result.

### Added

- `route`, `feedback`, `status`, `refill` and `mcp-serve` accept `--config` and `--state`. `feedback` and `refill` are new commands.
- `CascadedBTUCBRouter.transaction()` for sharing a state file between processes.
- MCP revision 2026-07-28 and the handshake revisions back to 2024-11-05.
- `bench --sweep`, `bench --format markdown`, and `docs/benchmark.json`.
- CI on Python 3.9 and 3.10, with the official MCP client, and for every command in the README.

### Changed

- Defaults: `exploration` 1.25 to 0.2 and `discount` 0.97 to 0.99, chosen on separate benchmark seeds.
- An arm without a `capability_prior` starts at an expected reward of 0.5 instead of 0.
- Among several local arms, a confidential request gets the best scoring one instead of the first.
- `comparator_arm` needs `comparator_reward`.
- Over MCP, `report_outcome` treats feedback as unverified unless `verified` is true, and tools need `initialize` or per-request metadata first.
- State files use schema 3. Files from 0.1.0 are read and converted; 0.1.0 cannot read the new ones.
- `bench` takes `--seeds` and reports regret; its old output fields are gone. `init-config` no longer overwrites a file without `--force`.
- Removed the `seed` argument of `CascadedBTUCBRouter`, which had no effect, and `setup.py`.
