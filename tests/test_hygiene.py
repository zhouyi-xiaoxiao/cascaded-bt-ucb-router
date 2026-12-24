import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import json
import re
import unittest
from cascaded_bt_ucb import RouterConfig, __version__

LOCAL_PATH_RE = re.compile(r"(?:/Users/[A-Za-z0-9._-]+|C:\\Users\\[A-Za-z0-9._-]+)")
SECRET_RE = re.compile(
    r"(?:gh" + r"p_[A-Za-z0-9]{20,}|github" + r"_pat_[A-Za-z0-9_]{20,}|"
    r"sk-[A-Za-z0-9_-]{24,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)
SKIP_DIRS = {".git", "__pycache__", ".venv", "build", "dist", ".pytest_cache"}


def _iter_text_files():
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in path.parts):
            continue
        if path.suffix in {".pyc", ".pyo", ".so", ".dylib", ".whl"}:
            continue
        if path.name == "test_hygiene.py":
            continue
        yield path


class HygieneTests(unittest.TestCase):
    def test_no_local_user_paths(self):
        hits = [
            str(p.relative_to(ROOT))
            for p in _iter_text_files()
            if LOCAL_PATH_RE.search(p.read_text(encoding="utf-8", errors="ignore"))
        ]
        self.assertEqual(hits, [])

    def test_no_secret_tokens(self):
        hits = [
            str(p.relative_to(ROOT))
            for p in _iter_text_files()
            if p.name != "test_taint.py" and SECRET_RE.search(p.read_text(encoding="utf-8", errors="ignore"))
        ]
        self.assertEqual(hits, [])

    def test_example_json(self):
        value = json.loads((ROOT / "examples/router_config.example.json").read_text(encoding="utf-8"))
        self.assertEqual(len(value["arms"]), 5)
        self.assertEqual(len(RouterConfig.from_dict(value).local_arms()), 2)

    def test_one_version_everywhere(self):
        self.assertIn(f'version: "{__version__}"', (ROOT / "CITATION.cff").read_text(encoding="utf-8"))
        changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"^## (\S+)", changelog, re.M)[0], __version__)

    def test_pyproject_stdlib_dependencies(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("dependencies = []", text)

    def test_expected_tree(self):
        for relative in (
            "LICENSE", "README.md", "SECURITY.md", "CONTRIBUTING.md", "CHANGELOG.md",
            "CITATION.cff", "llms.txt", "docs/COMPACTION_STANDARD.md",
            ".github/workflows/ci.yml",
        ):
            self.assertTrue((ROOT / relative).is_file(), relative)


if __name__ == "__main__":
    unittest.main()
