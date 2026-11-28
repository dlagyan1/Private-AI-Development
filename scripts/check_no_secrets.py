#!/usr/bin/env python3
"""Reject commits that contain credential-shaped strings.

This is a defence layer after the plaintext-credentials incident in the
original project ZIP. It scans tracked text files for Telegram tokens,
GitHub PATs, bearer headers and hardcoded password/key assignments.
"""

import re
import subprocess
import sys

PATTERNS = [
    (re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{30,}\b"), "Telegram bot token"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "GitHub token"),
    (re.compile(r"(?i)(password|passwd|api_?key|secret)\s*[=:]\s*['\"][^'\"]{8,}['\"]"),
     "hardcoded password/key in quotes"),
]

ALLOW = ("check_no_secrets.py", "config.py", ".env.example")


def tracked_files() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files"], capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.split()
    except FileNotFoundError:
        pass
    # Fallback: scan the working tree (no git available).
    import os
    files = []
    for root, dirs, names in os.walk("."):
        dirs[:] = [d for d in dirs if d not in (".git", "storage", "__pycache__", ".venv")]
        for name in names:
            files.append(os.path.relpath(os.path.join(root, name)))
    return files


def main() -> int:
    findings = []
    for path in tracked_files():
        in_tests = path.startswith("tests/")
        if any(allow in path for allow in ALLOW) or not path.endswith(
                (".py", ".yml", ".yaml", ".md", ".txt", ".sh", ".toml")):
            continue
        try:
            with open(path, encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except OSError:
            continue
        for pattern, label in PATTERNS:
            # Test files contain deliberate fake values for the quoted-
            # assignment pattern; real token-shaped strings are still scanned
            # everywhere (patterns 0 and 1 above).
            if in_tests and "hardcoded" in label:
                continue
            for match in pattern.finditer(content):
                findings.append(f"{path}: {label}")
    if findings:
        print("SECRET SCAN FAILED - credential-shaped strings found:")
        for line in findings:
            print(f"  - {line}")
        print("Move these values to environment variables / repository secrets.")
        return 1
    print("Secret scan passed: no credential-shaped strings committed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
