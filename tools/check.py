# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check staged documents with the workstation's prose-check and text-check."""

import subprocess

PROSE_SUFFIXES = (".md", ".rs", ".py", ".txt")


def documents() -> None:
    """Check the staged documents, which must equal the working files."""
    output = subprocess.check_output(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"]
    )
    files = [name for name in output.decode().split("\0") if name.endswith(PROSE_SUFFIXES)]
    if files:
        subprocess.run(["git", "diff", "--exit-code", "--", *files], check=True)
        subprocess.run(["prose-check", "--", *files], check=True)
    markdown = [name for name in files if name.endswith(".md")]
    if markdown:
        subprocess.run(["text-check", "--", *markdown], check=True)


if __name__ == "__main__":
    documents()
