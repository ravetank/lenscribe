"""Apply a CSV, then die without warning just before a chosen rename.

``os._exit`` skips every ``finally`` block and exit handler, as a power cut or a killed process
would. Usage: crash_during_apply.py CSV LOG RENAMES_BEFORE_CRASH
"""

import os
import sys
from pathlib import Path

import rename_by_content

CRASHED = 9


def main():
    csv_path, log_path, allowed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    real_rename = Path.rename
    done = 0

    def rename_then_crash(self, target):
        nonlocal done
        if self.suffix == ".png":
            if done == allowed:
                os._exit(CRASHED)
            done += 1
        return real_rename(self, target)

    Path.rename = rename_then_crash
    return rename_by_content.main(["--apply-csv", csv_path, "--rename-log", log_path])


if __name__ == "__main__":
    sys.exit(main())
