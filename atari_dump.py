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

"""
Atari artifact dump utility

Supports:
- atari_episodes.i32
- atari_frames.i32
- atari_states.bin

Formats are derived from atari_bench outputs.

----------------------------------------------------------------------
Artifact formats
----------------------------------------------------------------------

atari_episodes.i32
------------------
Binary stream of int32 triplets:
    [frame_idx, episode_score, game_index]

atari_frames.i32
----------------
Shape: Fixed-width records containing five int32 fields and one uint32 CRC field.

Fields:
    game_index
    taken_action
    reward
    end_of_episode:
        0 = normal
        1 = life lost
        2 = game over
        3 = scheduled-switch/max-no-reward
    agent_action
    crc32

atari_states.bin
----------------
Binary stream of variable-length entries:

    int32 frame_idx
    int32 game_index
    int32 size
    bytes state_blob (pickled ALE state)
* states indexed only by default (full dump can be huge)
"""

import argparse
import csv
import os
import pickle

import ale_py

from atari_bench import EPISODE_STRUCT, FRAME_STRUCT, STATE_HEADER_STRUCT

# ---------------------------------------------------------------------
# Episodes
# ---------------------------------------------------------------------


def dump_episodes(path, out_path, fmt="txt", head=None):
    rows = []

    with open(path, "rb") as f:
        count = 0
        while True:
            buf = f.read(EPISODE_STRUCT.size)
            if not buf:
                break

            frame, score, game = EPISODE_STRUCT.unpack(buf)
            rows.append((frame, score, game))

            count += 1
            if head and count >= head:
                break

    if fmt == "txt":
        with open(out_path, "w") as f:
            for r in rows:
                f.write(f"{r[0]} {r[1]} {r[2]}\n")

    elif fmt == "csv":
        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "score", "game_index"])
            writer.writerows(rows)


# ---------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------


def dump_frames(path, out_path, fmt="txt", head=None):
    rows = []

    with open(path, "rb") as f:
        count = 0
        while True:
            buf = f.read(FRAME_STRUCT.size)
            if not buf:
                break

            row = FRAME_STRUCT.unpack(buf)
            rows.append(row)

            count += 1
            if head and count >= head:
                break

    headers = [
        "game_index",
        "taken_action",
        "reward",
        "end_of_episode",
        "agent_action",
        "crc32",
    ]

    if fmt == "txt":
        with open(out_path, "w") as f:
            f.write(" ".join(headers) + "\n")
            for r in rows:
                f.write(" ".join(map(str, r)) + "\n")

    elif fmt == "csv":
        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)


# ---------------------------------------------------------------------
# States
# ---------------------------------------------------------------------


def inspect_states(path, out_path, fmt="csv", head=None, dump_states=False):
    offset = 0
    count = 0

    headers = ["frame", "game_index", "blob_size", "file_offset"]

    with open(path, "rb") as f, open(out_path, "w", newline="") as out:

        if fmt == "csv":
            writer = csv.writer(out)
            writer.writerow(headers)
        else:
            out.write(" ".join(headers) + "\n")

        while True:
            header = f.read(STATE_HEADER_STRUCT.size)
            if not header:
                break

            frame, game, size = STATE_HEADER_STRUCT.unpack(header)
            blob = f.read(size)

            row = (frame, game, size, offset)

            if fmt == "csv":
                writer.writerow(row)
            else:
                out.write(" ".join(map(str, row)) + "\n")

            if dump_states:
                state_dir = os.path.dirname(out_path)
                state = pickle.loads(blob)
                with open(os.path.join(state_dir, f"state_{frame}.pkl"), "wb") as sf:
                    pickle.dump(state, sf)

            offset += STATE_HEADER_STRUCT.size + size
            count += 1

            if head and count >= head:
                break


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("file")
    parser.add_argument("--format", choices=["txt", "csv"], default="txt")
    parser.add_argument("--head", type=int)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--dump_states", action="store_true")

    args = parser.parse_args()

    name = os.path.basename(args.file)
    file_type = None
    if "episodes" in name:
        file_type = "episodes"
    elif "frames" in name:
        file_type = "frames"
    elif "state" in name:
        file_type = "states"
    else:
        raise ValueError(f"Cannot infer file type from: {name}")

    input_dir = os.path.dirname(args.file)
    output_dir = args.output_dir or input_dir
    os.makedirs(output_dir, exist_ok=True)

    suffix = f".{args.format}"
    output_file = os.path.splitext(os.path.basename(args.file))[0]
    out_path = os.path.join(output_dir, f"{output_file}{suffix}")

    if file_type == "episodes":
        dump_episodes(args.file, out_path, args.format, args.head)

    elif file_type == "frames":
        dump_frames(args.file, out_path, args.format, args.head)

    elif file_type == "states":
        inspect_states(args.file, out_path, args.format, args.head, args.dump_states)

    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
