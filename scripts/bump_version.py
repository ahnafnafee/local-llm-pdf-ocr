"""Bump the package version for changes since its last version commit on main.

`feat` bumps the minor version, a breaking change (`!` or a BREAKING CHANGE
footer) the major version (the minor one while 0.x), and anything else the
patch version. Prints nothing when no package file changed.
"""

import argparse
from pathlib import Path
import re
import subprocess

PACKAGE_PATHS = ("src", "pyproject.toml", "uv.lock", "scripts/install.sh", "scripts/install.ps1")
VERSION_LINE = r'^version = "[0-9]+\.[0-9]+\.[0-9]+"$'
BREAKING_HEADER = re.compile(r"^[a-z]+(?:\([^\n]+\))?!: ")
FEATURE_HEADER = re.compile(r"^feat(?:\([^\n]+\))?: ")
BREAKING_FOOTER = re.compile(r"(?m)^BREAKING[ -]CHANGE: ")
LOCK_ENTRY = '[[package]]\nname = "local-llm-pdf-ocr"\n'


def git(*args):
    return subprocess.check_output(["git", *args], encoding="utf-8", errors="replace").strip()


def severity(message):
    subject, _, body = message.partition("\n")
    if subject.startswith("Merge pull request #"):
        # GitHub's default merge message puts the PR title after a blank line.
        subject = next(iter(body.strip().splitlines()), "")
    if BREAKING_HEADER.match(subject) or BREAKING_FOOTER.search(body):
        return 2
    return 1 if FEATURE_HEADER.match(subject) else 0


def bump(version, level):
    major, minor, patch = version
    if level == 2 and major == 0:
        level = 1
    return ((major + 1, 0, 0), (major, minor + 1, 0), (major, minor, patch + 1))[2 - level]


def next_version():
    import tomllib  # Python 3.11+; the release job runs 3.12, tests import this module on 3.10
    current = tomllib.loads(git("show", "HEAD:pyproject.toml"))["project"]["version"]
    base = git("log", "--first-parent", "-1", "--format=%H", "-G", VERSION_LINE, "--", "pyproject.toml")
    if not base:
        raise SystemExit("Cannot locate the previous version commit")
    if not git("diff", "--name-only", base, "HEAD", "--", *PACKAGE_PATHS):
        return current, None
    level = 0
    for commit in git("rev-list", f"{base}..HEAD").splitlines():
        # Inspect merge commits and their branch commits alike, so a default
        # merge subject cannot hide a feature.
        if git("diff", "--name-only", f"{commit}^", commit, "--", *PACKAGE_PATHS):
            level = max(level, severity(git("show", "-s", "--format=%B", commit)))
    version = bump(tuple(map(int, current.split("."))), level)
    return current, ".".join(map(str, version))


def apply_version(current, version):
    manifest, lock = Path("pyproject.toml"), Path("uv.lock")
    manifest_text = manifest.read_text(encoding="utf-8")
    lock_text = lock.read_text(encoding="utf-8")
    old_line, new_line = f'version = "{current}"', f'version = "{version}"'
    if manifest_text.splitlines().count(old_line) != 1 or lock_text.count(LOCK_ENTRY + old_line) != 1:
        raise SystemExit("pyproject.toml and uv.lock must agree on the package version")
    manifest.write_text(manifest_text.replace(old_line, new_line, 1), encoding="utf-8", newline="\n")
    lock.write_text(lock_text.replace(LOCK_ENTRY + old_line, LOCK_ENTRY + new_line, 1),
                    encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="update pyproject.toml and uv.lock")
    args = parser.parse_args()
    current, version = next_version()
    if version:
        if args.apply:
            apply_version(current, version)
        print(version)


if __name__ == "__main__":
    main()
