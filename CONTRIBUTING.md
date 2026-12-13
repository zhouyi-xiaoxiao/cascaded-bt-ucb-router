# Contributing

1. Use Python 3.9 or newer and the standard library only for runtime code.
2. Add focused `unittest` coverage for behavior changes.
3. Run `python3 -m unittest discover -s tests -v`, `python3 -m compileall src tests`, and `cascaded-router bench --seed 42` before opening a change.
4. Keep examples synthetic. Never commit credentials, private paths, personal records, or internal hostnames.
5. Keep the JSON-RPC surface backward compatible when possible.
