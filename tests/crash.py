"""Run dubframe, then die without warning around a chosen photo.

``os._exit`` skips every ``finally`` block and exit handler, as a killed process does.
Usage: crash.py before|after|during COUNT DUBFRAME_OPTIONS...

``before`` and ``after`` mean the COUNTth rename, and ``during`` means halfway through writing the
COUNTth copy.
"""

import os
import sys
from pathlib import Path

from dubframe import changes, cli

CRASHED = 9


def main():
    moment, count = sys.argv[1], int(sys.argv[2])
    real_rename = Path.rename
    done = 0

    def rename(self, target):
        nonlocal done
        if not str(target).endswith(".png"):
            return real_rename(self, target)
        done += 1
        if done == count and moment == "before":
            os._exit(CRASHED)
        result = real_rename(self, target)
        if done == count and moment == "after":
            os._exit(CRASHED)
        return result

    def half_copy(original, copy, _length):
        nonlocal done
        data = original.read()
        done += 1
        if done == count:
            copy.write(data[: len(data) // 2])
            copy.flush()
            os._exit(CRASHED)
        copy.write(data)

    if moment == "during":
        changes.copyfileobj = half_copy
    else:
        Path.rename = rename
    return cli.main(sys.argv[3:])


if __name__ == "__main__":
    sys.exit(main())
