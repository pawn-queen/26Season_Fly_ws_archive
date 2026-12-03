#!/usr/bin/env python3
"""Stop processes in the recorded tmux pane groups for one simulation run."""

import argparse
import os
from pathlib import Path
import signal
import time


def active_groups(groups, partition):
    if not groups:
        return set()
    marker = os.fsencode(f'GZ_PARTITION={partition}')
    active = set()
    for process in Path('/proc').iterdir():
        if not process.name.isdecimal():
            continue
        try:
            fields = (process / 'stat').read_bytes().rsplit(b') ', 1)[1].split()
            state, _, group, session = fields[:4]
            group = int(group)
            if state == b'Z' or group not in groups or int(session) != group:
                continue
            if marker in (process / 'environ').read_bytes().split(b'\0'):
                active.add(group)
        except (OSError, IndexError, ValueError):
            continue
    return active


def signal_groups(groups, sig):
    for group in groups:
        try:
            os.killpg(group, sig)
        except ProcessLookupError:
            pass


def wait_for_exit(groups, partition, seconds):
    deadline = time.monotonic() + seconds
    while groups := active_groups(groups, partition):
        if time.monotonic() >= deadline:
            break
        time.sleep(0.1)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('partition')
    parser.add_argument('pane_pids', nargs='+', type=int)
    args = parser.parse_args()
    groups = {pid for pid in args.pane_pids if pid > 1 and pid != os.getpgrp()}
    groups = active_groups(groups, args.partition)
    signal_groups(groups, signal.SIGTERM)
    remaining = wait_for_exit(groups, args.partition, seconds=3)
    signal_groups(remaining, signal.SIGKILL)
    if wait_for_exit(remaining, args.partition, seconds=1):
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
