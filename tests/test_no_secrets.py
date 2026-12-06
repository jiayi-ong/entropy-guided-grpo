"""The repository is public: fail if any file git would publish holds a token-shaped string.

The scan covers tracked files and untracked files that are not ignored, so a token is
caught before it is committed. The fake tokens below are built by concatenation, so this
file itself contains none.
"""

import re
import subprocess
from pathlib import Path

TOKEN_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{30,}"),  # Hugging Face
    re.compile(r"gh[pousr]_[A-Za-z0-9]{36,}"),  # GitHub classic tokens
    re.compile(r"github_pat_[A-Za-z0-9_]{60,}"),  # GitHub fine-grained tokens
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),  # Anthropic
]


def find_tokens(text: str) -> list[str]:
    """Return every token-shaped string in a text."""
    return [match.group(0) for pattern in TOKEN_PATTERNS for match in pattern.finditer(text)]


def test_find_tokens_detects_each_kind() -> None:
    fakes = [
        "hf_" + "a" * 34,
        "ghp_" + "b" * 36,
        "github_pat_" + "c" * 70,
        "sk-ant-" + "d" * 40,
    ]
    assert find_tokens(" ".join(fakes)) == fakes
    assert find_tokens("hf_short sk-ant-xxx ANTHROPIC_API_KEY=") == []


def test_repository_has_no_tokens() -> None:
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    found = {}
    for name in listed:
        path = Path(name)
        if path.is_file():
            tokens = find_tokens(path.read_bytes().decode("utf-8", errors="ignore"))
            if tokens:
                found[name] = [token[:8] + "..." for token in tokens]
    assert not found, f"Token-shaped strings found: {found}"
