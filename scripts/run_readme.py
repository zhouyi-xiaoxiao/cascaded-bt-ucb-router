"""Run every bash and python block of README.md, in order, in an empty folder.

``git clone`` of this repository's public address is redirected to the local
checkout, so the last local commit is what gets installed and tested.
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/zhouyi-xiaoxiao/cascaded-bt-ucb-router"


def main() -> int:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    script = ["set -euo pipefail"]
    for language, body in re.findall(r"^```(bash|python)\n(.*?)^```$", text, re.M | re.S):
        if language == "python":
            body = f"python - <<'README_BLOCK'\n{body}README_BLOCK\n"
        script.append(f"cat <<'README_ECHO'\n--- {language}\n{body}README_ECHO\n{body}")
    with tempfile.TemporaryDirectory() as folder:
        tools = Path(folder, "bin")
        tools.mkdir()
        # The README says python3; make that the interpreter running this script.
        shim = tools / "python3"
        shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        shim.chmod(0o755)
        work = Path(folder, "work")
        work.mkdir()
        env = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "VIRTUAL_ENV")}
        env.update(PATH=f"{tools}{os.pathsep}{env['PATH']}", GIT_CONFIG_COUNT="1",
                   GIT_CONFIG_KEY_0=f"url.{ROOT.as_uri()}.insteadOf", GIT_CONFIG_VALUE_0=URL)
        return subprocess.run(["bash", "-c", "\n".join(script)], cwd=work, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
