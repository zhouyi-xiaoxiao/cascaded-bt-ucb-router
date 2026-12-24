# Contributing

1. Use Python 3.9 or newer and the standard library only for runtime code.
2. Add focused `unittest` coverage for behavior changes.
3. Run `python3 -m unittest discover -s tests` before opening a change. `pip install '.[dev]'` adds the official MCP client; without it the two tests that use it are skipped.
4. `python3 scripts/run_readme.py` runs every command in the README against the last commit.
5. If a change moves the benchmark, regenerate `docs/benchmark.json` with `cascaded-router bench` and update the README table.
6. Keep examples synthetic. Never commit credentials, private paths, personal records, or internal hostnames.
7. Keep the MCP tools and the state file backward compatible when possible.
