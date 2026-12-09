#!/usr/bin/env python3
# Copyright 2026 The tt-iree Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Counts serial steps and concurrent waves in a --compile-to=stream dump.

Usage: count_stream_waves.py MODEL.stream.mlir

For each stream.cmd.execute region, prints the ops at the top level of the
region and, for each stream.cmd.concurrent wave, which commands it contains.
A wave with two or more stream.cmd.dispatch ops is a place where dispatches
could overlap on the device. Also prints the transient resource sizes that
the execute region binds (Stream packs all transients into one slab).
"""
import re
import sys
from collections import Counter

CMD = re.compile(r"\b(stream\.cmd\.\w+)")


def main(path):
    lines = open(path).read().splitlines()
    for start, line in enumerate(lines):
        if "stream.cmd.execute" not in line:
            continue
        sizes = sorted(set(re.findall(r"!stream\.resource<transient>\{%c(\d+)\}", line)))
        depth, top, wave = 0, [], None
        for body in lines[start + 1:]:
            text = body.strip()
            if depth == 0 and text.startswith("}"):
                break
            match = CMD.match(text)
            if match and depth == 0:
                top.append(match.group(1))
                if match.group(1) == "stream.cmd.concurrent":
                    wave = Counter()
            elif match and depth == 1 and wave is not None:
                wave[match.group(1)] += 1
            depth += text.count("{") - text.count("}")
            if depth == 0 and wave is not None and text.startswith("}"):
                waves.append(wave)
                wave = None
        print(f"execute at line {start + 1}: transient slab bytes {sizes}")
        print(f"  top-level ops: {dict(Counter(top))}")
        multi = [w for w in waves if w["stream.cmd.dispatch"] >= 2]
        print(f"  concurrent waves: {len(waves)}; with >= 2 dispatches: {len(multi)}")
        for i, w in enumerate(waves):
            print(f"    wave {i}: {dict(w)}")
        waves.clear()


waves = []
if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
