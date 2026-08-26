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

#
# Turn atari state into compressed video
import argparse
import bisect
import os
import pickle
import signal
import struct
import subprocess
import sys
import time
import zlib

import numpy as np
from ale_py import ALEInterface, LoggerMode, roms

from atari_bench import FRAME_DTYPE, STATE_HEADER_STRUCT, game_list


class Replayer:
    def __init__(self, frames, states, state_frames, games):
        self.frames = frames
        self.states = states
        self.state_frames = state_frames
        self.games = games

        self.ale = ALEInterface()
        self.ale.setLoggerMode(LoggerMode.Error)
        self.ale.setFloat("repeat_action_probability", 0.0)

        self.current_game = None

        self.next_f = None

    def _ensure_rom(self, game_index):
        if game_index < 0 or game_index >= len(self.games):
            raise RuntimeError(f"game_index {game_index} is not present in the game manifest ({len(self.games)} games)")
        name = self.games[game_index]

        if name != self.current_game:
            self.current_game = name
            print(f"loading rom: {name}")
            self.ale.loadROM(roms.get_rom_path(name))

    def _get_anchor(self, frame):
        idx = bisect.bisect_right(self.state_frames, frame) - 1
        if idx < 0:
            return None
        return self.state_frames[idx]

    def _restore(self, frame):
        anchor = self._get_anchor(frame)
        if anchor is None:
            raise RuntimeError(f'no checkpoint for frame {frame}')

        game_index, blob = self.states[anchor]
        self._ensure_rom(game_index)

        # initial state and state capture immediately following a terminal/forced
        # boundary, were captured after reset_game().
        if anchor == 0 or int(self.frames[anchor - 1]["done"]) > 1:
            self.ale.reset_game()

        st = pickle.loads(blob)
        self.ale.restoreState(st)

        self.next_f = anchor

    def _apply(self, f):
        frame_data = self.frames[f]

        # FRAME.game = game associated with the recorded observation/CRC
        g = int(frame_data["game"])
        taken_action = int(frame_data["action"])
        end_of_episode = int(frame_data["done"])

        self.ale.act(taken_action)

        if end_of_episode > 1:
            self._ensure_rom(g)
            self.ale.reset_game()

        self.next_f = f + 1

    def _check_crc(self, f, rgb):
        frame_data = self.frames[f]
        actual = zlib.crc32(rgb.tobytes()) & 0xFFFFFFFF
        expected = frame_data["crc"]
        if actual != expected:
            raise RuntimeError(f"MISMATCH at frame {f}: {actual} != {expected}")

    """
    For each requested frame range:
    - Find nearest checkpoint <= target frame
    - Restore ALE state from atari_states.bin
    - Replay actions from atari_frames.i32
    - Render RGB frames
    - Validate against stored CRC
    """

    def iter_frames(self, start_frame, end_frame):
        self._restore(start_frame)

        # fast-forward from the checkpoint to the requested first frame
        f = self.next_f
        while f < start_frame:
            self._apply(f)
            f += 1

        # render forward continuously
        frame = start_frame
        while frame < end_frame:
            self._apply(frame)

            rgb = np.array(self.ale.getScreenRGB(), copy=True)
            self._check_crc(frame, rgb)

            yield frame, rgb

            frame += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment_dir', type=str, default='.', help='directory with atari state files')
    parser.add_argument('--start_frame', type=int, default=0)
    parser.add_argument('--end_frame', type=int, default=None)
    args = parser.parse_args()

    games_path = os.path.join(args.experiment_dir, "games.txt")
    if os.path.isfile(games_path):
        with open(games_path) as f:
            games = [line.strip() for line in f if line.strip()]
    else:
        games = game_list

    # load frame data
    frames_path = f'{args.experiment_dir}/atari_frames.i32'
    try:
        frames = np.fromfile(frames_path, dtype=FRAME_DTYPE)
    except Exception:
        print(f'failed to load {frames_path}')
        sys.exit(1)

    total_frames = frames.shape[0]
    start_frame = args.start_frame
    end_frame = args.end_frame if args.end_frame is not None else total_frames

    if start_frame < 0 or start_frame >= total_frames:
        raise ValueError('invalid start_frame')

    if end_frame > total_frames:
        end_frame = total_frames

    if start_frame >= end_frame:
        raise ValueError('start_frame must be < end_frame')

    # load state checkpoints
    states = {}
    state_frames = []

    with open(f'{args.experiment_dir}/atari_states.bin', 'rb') as f:
        data = f.read()

    offset = 0
    total = len(data)

    while offset + STATE_HEADER_STRUCT.size <= total:
        frame_idx, game_index, size = STATE_HEADER_STRUCT.unpack_from(data, offset)

        if size <= 0 or offset + STATE_HEADER_STRUCT.size + size > total:
            break

        offset += STATE_HEADER_STRUCT.size
        buf = data[offset : offset + size]
        offset += size

        states[frame_idx] = (game_index, buf)
        state_frames.append(frame_idx)

    state_frames.sort()

    output_filename = f'{args.experiment_dir}/atari_{start_frame}_{end_frame}.mp4'

    # Launch ffmpeg subprocess
    ffmpeg = subprocess.Popen(
        [
            'ffmpeg',
            '-y',
            '-f',
            'rawvideo',
            '-vcodec',
            'rawvideo',
            '-pix_fmt',
            'rgb24',
            '-s',
            '160x210',
            '-framerate',
            '60',
            '-i',
            '-',  # read from stdin
            '-r',
            '60',
            '-an',
            '-c:v',
            'libx264',
            '-preset',
            'fast',
            '-pix_fmt',
            'yuv420p',
            '-crf',
            '18',
            '-g',
            '60',
            output_filename,
        ],
        stdin=subprocess.PIPE,
    )
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)

    rp = Replayer(
        frames=frames,
        states=states,
        state_frames=state_frames,
        games=games,
    )

    start_time = time.time()
    for f, rgb in rp.iter_frames(start_frame, end_frame):
        try:
            ffmpeg.stdin.write(rgb.tobytes())
        except BrokenPipeError:
            raise RuntimeError("ERROR: ffmpeg died")

    ffmpeg.stdin.close()
    ffmpeg.wait()

    print(f"Wrote {output_filename}")
    print(f"Completed in {(time.time() - start_time):.2f}s")


if __name__ == '__main__':
    main()
