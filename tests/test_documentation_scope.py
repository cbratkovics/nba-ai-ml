"""Keep published documentation focused on the project and its evidence."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PERSONAL_DOC = re.compile(
    r"\b(?:r[eé]sum[eé]\.(?:mdx?|rst)|r[eé]sum[eé] bullets?|interview (?:prep\w*|stories|scripts?)"
    r"|recruiter (?:outreach|messages?)|career coaching)\b",
    re.IGNORECASE,
)


def test_public_documentation_scope():
    # Check tracked prose only. Local drafts, generated files and code are out of scope.
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, text=True)
    findings = []
    for name in tracked.split("\0"):
        path = ROOT / name
        if path.suffix.lower() not in {".md", ".mdx", ".rst"} or not path.is_file():
            continue
        if PERSONAL_DOC.search(name) or PERSONAL_DOC.search(path.read_text(encoding="utf-8")):
            findings.append(name)
    assert not findings, f"Review documentation scope in {findings}"


def test_scope_distinguishes_personal_material_from_technical_language():
    assert PERSONAL_DOC.search("Résumé bullets")
    assert PERSONAL_DOC.search("# Interview preparation")
    assert PERSONAL_DOC.search("Recruiter outreach")
    assert not PERSONAL_DOC.search("Resume the nightly job after a failed export.")
    assert not PERSONAL_DOC.search("Player career averages and replay evidence.")
