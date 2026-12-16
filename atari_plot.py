#!/usr/bin/env python3
# Copyright 2026 Keen Technologies, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import os
import re
import sys

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Plot Atari benchmark rolling geometric-mean results")
    parser.add_argument("rolling_files", nargs="+", help="rolling_*.npy files written by atari_analyze.py")
    parser.add_argument("--output", help="output PNG path")
    parser.add_argument("--title", help="plot title")
    parser.add_argument("--label", action="append", help="plot label, repeat once per input file")
    parser.add_argument("--show_seeds", action="store_true", help="also plot individual seed curves")
    parser.add_argument(
        "--max_points",
        type=int,
        default=10_000,
        help="maximum plotted points per curve, where 0 disables downsampling (default: 10000)",
    )
    return parser.parse_args()


def parse_window(path):
    name = os.path.basename(path)
    match = re.fullmatch(r"rolling_([0-9]+(?:\.[0-9]+)?)([kMG]?)\.npy", name, re.IGNORECASE)
    if match is None:
        raise ValueError(f"can't determine rolling window from filename: {name}")

    value = float(match.group(1))
    unit = match.group(2).lower()
    scale = {"": 1, "k": 1_000, "m": 1_000_000, "g": 1_000_000_000}[unit]
    return int(value * scale)


def format_frames(frames):
    frames = float(frames)
    for unit, scale in (("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(frames) >= scale:
            return f"{frames / scale:g}{unit}"
    return f"{frames:g}"


def default_label(path):
    parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
    return parent or os.path.splitext(os.path.basename(path))[0]


def sample_rows(num_rows, max_points):
    if max_points <= 0 or num_rows <= max_points:
        return slice(None)
    return np.linspace(0, num_rows - 1, max_points, dtype=np.int64)


def main():
    args = parse_args()

    if args.label is not None and len(args.label) != len(args.rolling_files):
        print("ERROR: --label must be specified once per input file", file=sys.stderr)
        sys.exit(1)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter
    except ImportError:
        print("ERROR: matplotlib is required to generate plots", file=sys.stderr)
        sys.exit(1)

    labels = args.label or [default_label(path) for path in args.rolling_files]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=140)

    for path, label in zip(args.rolling_files, labels):
        if not os.path.isfile(path):
            print(f"ERROR: rolling file not found: {path}", file=sys.stderr)
            sys.exit(1)

        try:
            window = parse_window(path)
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            sys.exit(1)

        data = np.load(path, mmap_mode="r", allow_pickle=False)
        if data.ndim != 2 or data.shape[1] < 2:
            print(f"ERROR: invalid rolling data shape in {path}: {data.shape}", file=sys.stderr)
            sys.exit(1)

        rows = sample_rows(len(data), args.max_points)
        sampled = data[rows]

        frame = np.arange(window, window + len(data), dtype=np.int64)[rows]
        aggregate = sampled[:, -1]

        (line,) = ax.plot(frame, aggregate, linewidth=2.0, label=label)

        if args.show_seeds:
            color = line.get_color()
            for seed in range(sampled.shape[1] - 1):
                ax.plot(frame, sampled[:, seed], linewidth=0.8, alpha=0.25, color=color, zorder=line.get_zorder() - 1)

    ax.set_xlabel("Training frames")
    ax.set_ylabel("Geometric mean RPM")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: format_frames(value)))
    ax.grid(True, alpha=0.2)

    if args.title:
        ax.set_title(args.title)
    elif len(args.rolling_files) == 1:
        ax.set_title(labels[0])

    if len(args.rolling_files) > 1 or args.label is not None:
        ax.legend(frameon=False)

    fig.tight_layout()

    if args.output:
        out_path = args.output
    elif len(args.rolling_files) == 1:
        out_path = os.path.splitext(args.rolling_files[0])[0] + ".png"
    else:
        out_path = "rolling_compare.png"

    fig.savefig(out_path)
    plt.close(fig)
    print(f"plot output: {out_path}")


if __name__ == "__main__":
    main()
