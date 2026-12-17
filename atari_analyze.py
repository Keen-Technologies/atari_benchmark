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
import itertools
import math
import os
import sys

import numpy as np

from atari_bench import game_list, read_frame_count, read_frame_stats, read_frames


def format_frames(frames):
    # 400k / 1.6M / 2M
    for unit, scale in (("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if frames >= scale:
            return f"{frames / scale:g}{unit}"
    return str(frames)


def rolling_rpm(frame_path, window_length, num_windows):
    # RPM over the trailing `window_length` frames; index i = window ending at frame i.
    # The window is reset at every game switch.
    # For the first window_length frames of a cycle it covers only the frames since the switch.
    # As in read_frame_stats, the reward on the frame that switches games belongs to the previous game.
    frames = read_frames(frame_path)
    reward = frames["reward"]
    cum = np.concatenate(([0], np.cumsum(reward, dtype=np.int64)))  # cum[e] = reward over the first e records
    rpm = np.full(num_windows, np.nan)
    switches = np.flatnonzero(frames["game"][1:] != frames["game"][:-1]) + 2  # first reward index of each new cycle
    starts = np.concatenate(([0], switches))
    ends = np.concatenate((switches, [len(frames)]))
    for start, end in zip(starts, ends):
        e = np.arange(start + 1, min(end, num_windows) + 1)  # window end frames (exclusive index), row = e - 1
        width = np.minimum(window_length, e - start)
        rpm[e - 1] = (cum[e] - cum[e - width]) / (width / 3600.0)
    return rpm


def save_rolling(experiment_dir, frame_paths, experiment_length, num_seeds, instances_per_seed, window_length):
    # per seed: GM over instances of the rolling RPM (floor 1, as in the tables); across seeds: GM of those
    num_windows = experiment_length  # index i = window ending at frame i (partial window before window_length)
    if num_windows < 1:
        print(f"WARNING: {experiment_dir} has no frames, skipping --save_rolling")
        return
    seed_log_gm = np.zeros((num_seeds, num_windows))
    for seed in range(num_seeds):
        for instance in range(instances_per_seed):
            idx = instance + seed * instances_per_seed
            rpm = rolling_rpm(frame_paths[idx], window_length, num_windows) if idx < len(frame_paths) else np.nan
            seed_log_gm[seed] += np.log(np.maximum(rpm, 1.0)) / instances_per_seed
    seed_gm = np.exp(seed_log_gm)  # (seeds, windows); NaN until every instance reached the window
    gm = np.exp(np.mean(seed_log_gm, axis=0))  # (windows,): GM across seeds
    out = np.column_stack((seed_gm.T, gm)).astype(np.float32)  # (windows, seeds + 1): per-seed columns, GM last
    out_path = os.path.join(experiment_dir, f"rolling_{format_frames(window_length)}.npy")
    np.save(out_path, out)
    print(f"rolling output: {out_path} {tuple(out.shape)}")


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze Atari experiment results")
    parser.add_argument("experiments", nargs="*", help="Experiment directories")
    parser.add_argument("--experiment_dir", default="atari_results", help="Base directory for experiments.")
    parser.add_argument(
        "--tail_frames",
        type=int,
        default=400_000,
        help="Compute RPM over only the final N frames of each game run; -1 = whole run",
    )
    parser.add_argument(
        "--save_rolling",
        action="store_true",
        help="Save rolling geometric-mean results for learning curves (window reset at every game switch)",
    )
    parser.add_argument(
        "--rolling_window",
        type=int,
        default=400_000,
        help="Trailing frame window used to compute each --save_rolling RPM point",
    )
    args = parser.parse_args()

    if args.rolling_window <= 0:
        parser.error("--rolling_window must be greater than 0")

    return args


def main():
    args = parse_args()

    # if no parameters, assume the current directory
    if not args.experiments:
        experiment_dirs = ['.']
    else:
        experiment_dirs = []
        for d in args.experiments:
            if os.path.sep in d:
                experiment_dirs.append(d)
            else:
                experiment_dirs.append(os.path.join(args.experiment_dir, d))

    experiment_titles = []
    experiment_scores = []
    experiment_lengths = []  # frames per instance, one entry per experiment
    experiment_num_seeds = None
    analysis_game_names = None

    for experiment_dir in experiment_dirs:
        if not os.path.isdir(experiment_dir):
            print(f"ERROR: experiment_dir not found: {experiment_dir}")
            sys.exit(1)

        instance_frame_stats = []
        instance_frame_counts = []
        instance_frame_paths = []
        instance_game_manifests = []

        # load instances until we hit a missing instance directory
        for instance in itertools.count(0, 1):
            inst_dir = os.path.join(experiment_dir, str(instance))
            if not os.path.isdir(inst_dir):
                break

            frame_path = os.path.join(inst_dir, "atari_frames.i32")
            if not os.path.isfile(frame_path):
                print(f"WARNING: missing {frame_path}, stopping instance scan")
                break

            stats = read_frame_stats(frame_path, tail_frames=None if args.tail_frames == -1 else args.tail_frames)
            instance_frame_counts.append(read_frame_count(frame_path))
            instance_frame_paths.append(frame_path)

            games_path = os.path.join(inst_dir, "games.txt")
            if os.path.isfile(games_path):
                with open(games_path) as f:
                    games = [line.strip() for line in f if line.strip()]
            else:
                games = game_list

            instance_frame_stats.append(stats)
            instance_game_manifests.append(games)

        if not instance_frame_stats:
            print(f"ERROR: no valid instances found in {experiment_dir}")
            sys.exit(1)

        # 'shuffle_games' makes game indices instance-local because each instance may have a
        # differently ordered games.txt. Decode frame indices to names and normalize them here.
        used_game_names = set()
        for stats, games in zip(instance_frame_stats, instance_game_manifests):
            for raw_game, _ in stats:
                if raw_game < 0 or raw_game >= len(games):
                    print(f"ERROR: game index {raw_game} is not present in the manifest for {experiment_dir}")
                    sys.exit(1)
                used_game_names.add(games[raw_game])

        game_names = [name for name in game_list if name in used_game_names]
        game_names.extend(sorted(used_game_names - set(game_list)))
        game_name_to_index = {name: i for i, name in enumerate(game_names)}
        num_games = len(game_names)

        if analysis_game_names is None:
            analysis_game_names = game_names
        elif game_names != analysis_game_names:
            print("ERROR: experiments use different game sets, cannot compare them directly")
            sys.exit(1)

        num_instances = len(instance_frame_stats)

        # if more than num_games, there are multiple random seeds for each
        num_seeds = max(1, num_instances // num_games)
        instances_per_seed = min(num_instances, num_games)

        if experiment_num_seeds is not None and experiment_num_seeds != num_seeds:
            print(
                f"ERROR: experiments must have the same number of seeds "
                f"({experiment_dirs[0]} has {experiment_num_seeds}, "
                f"{experiment_dir} has {num_seeds})"
            )
            sys.exit(1)
        else:
            experiment_num_seeds = num_seeds

        # determine number of cycles
        num_cycles = 0
        for stats in instance_frame_stats:
            for _, cycle in stats:
                num_cycles = max(num_cycles, cycle + 1)

        print(f"{experiment_dir}: {num_instances} instances, {num_cycles} cycles, {num_seeds} seeds")

        for seed in range(num_seeds):
            if num_cycles > 1 and len(experiment_dirs) > 1:
                print("ERROR: can't report multiple multi-cycle experiments at once")
                sys.exit(1)

            game_rewards = np.zeros((num_games, num_cycles), dtype=float)
            game_frames = np.zeros((num_games, num_cycles), dtype=np.int64)

            for instance in range(instances_per_seed):
                idx = instance + seed * instances_per_seed
                if idx >= num_instances:
                    break

                stats = instance_frame_stats[idx]
                games = instance_game_manifests[idx]
                for (raw_game, cycle), stat in stats.items():
                    name = games[raw_game]
                    g = game_name_to_index[name]
                    game_rewards[g, cycle] += stat["reward"]
                    game_frames[g, cycle] += stat["frames"]

            # report in rewards per minute (3600 frames @ 60 Hz)
            game_frames = game_frames.clip(min=1)
            game_scores = game_rewards / (game_frames / 3600.0)

            if (game_scores < 1).any():
                print(f"WARNING: some game_scores in {experiment_dir} < 1, clamping to 1")
                game_scores = game_scores.clip(min=1)

            experiment_scores.append(game_scores)

            title = os.path.basename(os.path.normpath(experiment_dir))
            if num_seeds > 1:
                title = f"{title}:{seed}"
            experiment_titles.append(title)

        experiment_lengths.append(max(instance_frame_counts))

        if args.save_rolling:
            save_rolling(
                experiment_dir,
                instance_frame_paths,
                max(instance_frame_counts),
                num_seeds,
                instances_per_seed,
                args.rolling_window,
            )

    lengths = sorted(set(experiment_lengths))
    print("Total experiment length: " + ", ".join(format_frames(n) for n in lengths) + " frames")
    tail_desc = "whole run" if args.tail_frames == -1 else f"final {format_frames(args.tail_frames)} frames"
    print(f"Rewards per minute ({tail_desc})")
    if num_cycles > 1:
        geometric_means = []

        for exp, title in enumerate(experiment_titles):
            if exp > 0:
                print()

            print(title)

            print(f"{'':17}", end="")
            for cycle in range(num_cycles):
                print(f"{f'c{cycle}':>8}", end="")
            print()

            print(f"{'':17}", end="")
            for _ in range(num_cycles):
                print(" --------", end="")
            print()

            game_scores = experiment_scores[exp]

            for game in range(num_games):
                print(f"{game_names[game]:16} ", end="")
                for cycle in range(num_cycles):
                    print(f"{game_scores[game, cycle]:8.1f}", end="")
                print()

            print("----------------")
            print(f"{'GEOMETRIC MEAN':16} ", end="")

            seed_geometric_means = []
            for cycle in range(num_cycles):
                geometric_mean = np.exp(np.mean(np.log(game_scores[:, cycle])))
                seed_geometric_means.append(geometric_mean)
                print(f"{geometric_mean:8.1f}", end="")
            print()

            geometric_means.append(seed_geometric_means)

        if num_seeds > 1:
            mean_geometric_means = np.exp(np.mean(np.log(geometric_means), axis=0))

            print(f"\nGeometric mean across {num_seeds} seeds:", end="")
            for geometric_mean in mean_geometric_means:
                print(f"{geometric_mean:8.1f}", end="")
            print()
    else:
        # multi-experiment or single-cycle
        report_titles = experiment_titles
        report_scores = experiment_scores
        report_geometric_means = None

        if len(experiment_dirs) > 1 and experiment_num_seeds > 1:
            report_titles = []
            report_scores = []
            report_geometric_means = []

            for exp, experiment_dir in enumerate(experiment_dirs):
                start = exp * experiment_num_seeds
                end = start + experiment_num_seeds
                seed_scores = np.stack(experiment_scores[start:end])

                report_titles.append(os.path.basename(os.path.normpath(experiment_dir)))
                report_scores.append(np.exp(np.mean(np.log(seed_scores), axis=0)))

                seed_geometric_means = [np.exp(np.mean(np.log(scores[:, 0]))) for scores in seed_scores]
                report_geometric_means.append(np.exp(np.mean(np.log(seed_geometric_means))))

        print(f"{'':17}", end="")
        for exp, title in enumerate(report_titles):
            print(f"{title:>8}", end="")
            if exp > 0:
                print(' ' * 5, end='')
        print()

        print(f"{'':17}", end="")
        for exp, _ in enumerate(report_titles):
            print(" -------", end="")
            if exp > 0:
                print(' ' * 5, end='')
        print()

        dwl_count = np.zeros((len(report_titles), 3), dtype=np.int32)
        for instance in range(instances_per_seed):
            print(f"{game_names[instance % num_games]:16} ", end="")
            for exp in range(len(report_titles)):
                print(f"{report_scores[exp][instance, 0]:8.1f}", end="")
                if exp > 0:
                    ratio = report_scores[exp][instance, 0] / report_scores[0][instance, 0]
                    log_ratio = math.log(ratio)
                    print(f"{log_ratio:5.1f}", end="")
                    dwl_count[exp][int(np.sign(log_ratio))] += 1
            print()

        print("----------------")
        if len(report_titles) > 1:
            print(f"{'WIN:LOSS RATIO':16} ", end="")
            for exp in range(len(report_titles)):
                print(" " * 8, end="")
                if exp > 0:
                    print(f"{dwl_count[exp][1]:2}:{dwl_count[exp][-1]:2}", end="")
            print()

        print(f"{'GEOMETRIC MEAN':16} ", end="")
        total = 0
        for exp in range(len(report_titles)):
            if report_geometric_means is not None:
                geometric_mean = report_geometric_means[exp]
            else:
                geometric_mean = np.exp(np.mean(np.log(report_scores[exp][:, 0])))
            total += math.log(geometric_mean)
            print(f"{geometric_mean:8.1f}", end="")
            if exp > 0:
                print(' ' * 5, end='')
        print()
        if len(experiment_dirs) == 1 and num_seeds > 1:
            print(f"Geometric mean across {num_seeds} seeds: {math.exp(total / num_seeds):.1f}")


if __name__ == "__main__":
    main()
