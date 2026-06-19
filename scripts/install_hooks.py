"""
Install the project's Git hooks into .git/hooks/.

Usage:
    python scripts/install_hooks.py
    python scripts/install_hooks.py --uninstall

On Windows, Git hooks must be executable shell scripts — this script
sets the correct permissions on Unix/Mac and creates a .bat shim on Windows.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import stat
import sys
from pathlib import Path

HOOKS_SRC = Path(__file__).resolve().parent / "git_hooks"
HOOKS_DST = Path(__file__).resolve().parent.parent / ".git" / "hooks"

HOOKS_TO_INSTALL = ["pre-push"]


def install() -> None:
    if not HOOKS_DST.exists():
        print(f"ERROR: .git/hooks directory not found at {HOOKS_DST}")
        print("Make sure you're running this from the project root inside a git repo.")
        sys.exit(1)

    for hook_name in HOOKS_TO_INSTALL:
        src = HOOKS_SRC / hook_name
        dst = HOOKS_DST / hook_name

        if not src.exists():
            print(f"WARNING: Hook source not found: {src}")
            continue

        # Back up existing hook
        if dst.exists():
            backup = dst.with_suffix(".backup")
            shutil.copy2(dst, backup)
            print(f"  Backed up existing {hook_name} → {backup.name}")

        shutil.copy2(src, dst)

        # Make executable on Unix/Mac
        if platform.system() != "Windows":
            current = dst.stat().st_mode
            dst.chmod(current | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        print(f"  ✓ Installed: {hook_name}")

    print("\nHooks installed successfully.")
    print("The pre-push hook will run a fast eval (20 samples) before any push")
    print("that modifies files under prompts/.\n")
    print("Environment variables:")
    print("  MRDS_FULL_EVAL=1     — run the full 60-sample eval (slow)")
    print("  MRDS_BLOCK_ON_WARN=1 — block pushes on WARN, not just CRITICAL")
    print("  git push --no-verify — bypass the hook entirely\n")


def uninstall() -> None:
    for hook_name in HOOKS_TO_INSTALL:
        dst = HOOKS_DST / hook_name
        backup = dst.with_suffix(".backup")

        if dst.exists():
            dst.unlink()
            print(f"  Removed: {hook_name}")

        if backup.exists():
            shutil.move(str(backup), dst)
            print(f"  Restored backup: {hook_name}")

    print("Hooks uninstalled.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--uninstall", action="store_true")
    args = parser.parse_args()

    if args.uninstall:
        uninstall()
    else:
        install()
