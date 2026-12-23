# -*- coding: utf-8 -*-
"""Ask Windows not to idle-sleep while long experiments run.

Uses SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED), the call media players
use. It changes no power settings; the request ends when this process exits. A user can
still sleep the machine manually or by closing the lid.

    python experiments/keep_awake.py --hours 12          # standalone, e.g. next to a queue
    from keep_awake import keep_awake; keep_awake()      # inside a runner, for its lifetime
"""
import argparse
import os
import sys
import time

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def keep_awake():
    if sys.platform != 'win32':
        return False
    import ctypes
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hours', type=float, default=12.0)
    ap.add_argument('--stop-file', default=os.path.join('results', 'final', 'logs', 'STOP_KEEP_AWAKE'))
    a = ap.parse_args()
    end = time.time() + 3600 * a.hours
    print(f'keep-awake active for up to {a.hours} h (create {a.stop_file} to stop early)', flush=True)
    while time.time() < end and not os.path.exists(a.stop_file):
        keep_awake()
        time.sleep(60)


if __name__ == '__main__':
    main()
