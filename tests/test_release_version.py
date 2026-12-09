import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "bump_version", Path(__file__).resolve().parents[1] / "scripts" / "bump_version.py"
)
bump_version = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bump_version)
bump, severity = bump_version.bump, bump_version.severity


def test_severity_reads_conventional_commits():
    assert severity("fix(ocr): x") == 0
    assert severity("docs: y") == 0
    assert severity("feat(cli): y") == 1
    assert severity("feat(ocr)!: y") == 2
    assert severity("refactor: x\n\nBREAKING CHANGE: removed y") == 2


def test_merge_commit_uses_the_pr_title():
    assert severity("Merge pull request #9 from a/b\n\nfeat(web): new UI") == 1


def test_bump_levels():
    assert bump((0, 3, 2), 0) == (0, 3, 3)
    assert bump((0, 3, 2), 1) == (0, 4, 0)
    assert bump((0, 3, 2), 2) == (0, 4, 0)  # breaking stays minor before 1.0
    assert bump((1, 2, 3), 2) == (2, 0, 0)
