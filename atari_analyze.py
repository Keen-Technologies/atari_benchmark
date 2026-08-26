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

from atari_bench import game_list, read_episodes, read_frame_stats


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze Atari experiment results")
    parser.add_argument("experiments", nargs="*", help="Experiment directories")
    parser.add_argument("--experiment_dir", default="atari_results", help="Base directory for experiments.")
    parser.add_argument("--plot", action="store_true", help="Write plot to disk. requires matplotlib")
    parser.add_argument(
        "--tail_pct",
        type=float,
        default=None,
        help="Use only the last fraction of frames when computing RPM (e.g. 0.2 = last 20%%)",
    )
    return parser.parse_args()


def plot_single_cycle(experiment_dir, instance_episodes, game_names, num_seeds, instances_per_seed):
    num_games = len(game_names)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import TABLEAU_COLORS
    except ImportError:
        print("WARNING: matplotlib not installed, skipping plot_single_cycle")
        return

    cols = min(4, int(np.ceil(np.sqrt(num_games))))
    rows = int(np.ceil(num_games / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.5, rows * 3.8), dpi=140)
    axes = np.array(axes).reshape(-1)

    line_color = "tab:orange"
    seed_colors = [c for name, c in TABLEAU_COLORS.items() if name != line_color]

    # scale alpha based on number of seeds
    t = min(num_seeds, 8) / 8
    seed_alpha = 0.5 - (0.5 - 0.15) * t

    game_x = [[[] for _ in range(num_seeds)] for _ in range(num_games)]
    game_y = [[[] for _ in range(num_seeds)] for _ in range(num_games)]

    for seed in range(num_seeds):
        for instance in range(instances_per_seed):
            episodes = instance_episodes[instance + seed * instances_per_seed]

            for e in range(len(episodes)):
                ep = episodes[e]

                end_frame = int(ep["frame"])
                reward = float(ep["score"])
                g = int(ep["game"])

                if e == 0:
                    delta = end_frame
                else:
                    delta = end_frame - int(episodes[e - 1]["frame"])

                if delta <= 0:
                    continue

                rr = reward / (delta / 3600.0)

                game_x[g][seed].append(end_frame)
                game_y[g][seed].append(rr)

    x_scale = 1e3

    max_frame_all = 0
    for g in range(num_games):
        for arr in game_x[g]:
            if arr:
                max_frame_all = max(max_frame_all, max(arr))
    max_frame_all_k = max_frame_all / x_scale

    def _get_step_val(max_val):
        raw_step = max_val / 8
        for s in [10, 20, 25, 50, 100, 200]:
            if raw_step <= s:
                return s
        return 200

    step = _get_step_val(max_frame_all_k)
    max_tick = int(np.ceil(max_frame_all_k / step) * step)
    xticks = np.arange(0, max_tick + 1, step)

    x_label = "Frame (K)"
    y_label = "RPM"

    for g in range(num_games):
        ax = axes[g]
        ax.set_facecolor("white")
        ax.grid(False)

        for spine in ax.spines.values():
            spine.set_linewidth(0.5)

        all_x = []
        all_y = []

        legend_handles = []
        legend_labels = []

        # per-seed scatter of episode data
        for seed in range(num_seeds):
            xs = np.asarray(game_x[g][seed])
            ys = np.asarray(game_y[g][seed])

            if xs.size == 0:
                continue

            order = np.argsort(xs)
            xs = xs[order]
            ys = ys[order]

            xs_scaled = xs / x_scale

            # downsample
            if xs.size > 200:
                idx = np.linspace(0, xs.size - 1, 200).astype(int)
                xs_plot = xs_scaled[idx]
                ys_plot = ys[idx]
            else:
                xs_plot = xs_scaled
                ys_plot = ys

            sc = ax.scatter(xs_plot, ys_plot, s=8, alpha=seed_alpha, color=seed_colors[seed % len(seed_colors)])

            legend_handles.append(sc)
            legend_labels.append(f"s{seed}")

            all_x.append(xs_scaled)
            all_y.append(ys)

        if not all_x:
            ax.set_title(game_names[g], fontsize=12)
            continue

        xs_all = np.concatenate(all_x)
        ys_all = np.concatenate(all_y)

        bins = int(np.clip(len(xs_all) // 5, 50, 100))
        xmin, xmax = xs_all.min(), xs_all.max()
        bin_edges = np.linspace(xmin, xmax, bins + 1)

        bin_vals = [[] for _ in range(bins)]

        for seed in range(num_seeds):
            xs = np.asarray(game_x[g][seed]) / x_scale
            ys = np.asarray(game_y[g][seed])

            if xs.size == 0:
                continue

            inds = np.searchsorted(bin_edges, xs, side='right') - 1
            for i, y in zip(inds, ys):
                if 0 <= i < bins:
                    bin_vals[i].append(y)

        bin_means = np.array([np.mean(v) if v else np.nan for v in bin_vals])
        valid = ~np.isnan(bin_means)

        if valid.sum() >= 1:
            x_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            x_centers = x_centers[valid]
            y_vals = bin_means[valid]

            # anchor first point
            x0 = xs_all.min()
            y0 = ys_all[np.argmin(xs_all)]

            x_centers = np.insert(x_centers, 0, x0)
            y_vals = np.insert(y_vals, 0, y0)

            if y_vals.size >= 10:
                k = 5
                smooth = np.convolve(y_vals, np.ones(k) / k, mode='valid')
                smooth_x = x_centers[4:]
            else:
                smooth = y_vals
                smooth_x = x_centers

            (line,) = ax.plot(smooth_x, smooth, linewidth=2.0, color=line_color, zorder=10)

            legend_handles.append(line)
            legend_labels.append("mean")

        ax.set_xlim(0, max_frame_all_k)
        ax.set_xticks(xticks)

        ax.set_title(game_names[g], fontsize=12)
        ax.set_xlabel(x_label, fontsize=10)
        ax.set_ylabel(y_label, fontsize=10)
        ax.tick_params(labelsize=9)

        ax.legend(legend_handles, legend_labels, fontsize=8, loc="upper left", frameon=False)

    for i in range(num_games, len(axes)):
        axes[i].axis("off")

    title = os.path.basename(os.path.normpath(experiment_dir))
    title = title.replace("_", " ")
    fig.suptitle(title, fontsize=14, fontweight='semibold')

    plt.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.08, hspace=0.35, wspace=0.2)

    out_path = os.path.join(experiment_dir, "analyze_results.png")
    plt.savefig(out_path)
    plt.close(fig)

    print(f"plot output: {out_path}")


def plot_multi_experiment(experiment_dirs, experiment_titles, experiment_instance_episodes, game_names):
    num_games = len(game_names)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import TABLEAU_COLORS
    except ImportError:
        print("WARNING: matplotlib not installed, skipping plot_multi_experiment")
        return

    cols = min(4, int(np.ceil(np.sqrt(num_games))))
    rows = int(np.ceil(num_games / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.5, rows * 3.8), dpi=140)
    axes = np.array(axes).reshape(-1)

    exp_colors = [c for name, c in TABLEAU_COLORS.items()]

    x_scale = 1e3
    x_label = "Frame (K)"
    y_label = "RPM"

    max_frame_all = 0
    for exp_idx in range(len(experiment_dirs)):
        instance_episodes = experiment_instance_episodes[exp_idx]

        num_instances = len(instance_episodes)
        if num_instances == 0:
            continue

        num_seeds = max(1, num_instances // num_games)
        instances_per_seed = min(num_instances, num_games)

        for seed in range(num_seeds):
            for instance in range(instances_per_seed):
                episodes = instance_episodes[instance + seed * instances_per_seed]

                for e in range(len(episodes)):
                    end_frame = int(episodes[e]["frame"])
                    if end_frame > max_frame_all:
                        max_frame_all = end_frame

    max_frame_all_k = max_frame_all / x_scale

    def _get_step_val(max_val):
        raw_step = max_val / 8
        for s in [10, 20, 25, 50, 100, 200]:
            if raw_step <= s:
                return s
        return 200

    step = _get_step_val(max_frame_all_k)
    max_tick = int(np.ceil(max_frame_all_k / step) * step)
    xticks = np.arange(0, max_tick + 1, step)

    for g in range(num_games):
        ax = axes[g]
        ax.set_facecolor("white")
        ax.grid(False)

        for spine in ax.spines.values():
            spine.set_linewidth(0.5)

        for exp_idx in range(len(experiment_dirs)):
            instance_episodes = experiment_instance_episodes[exp_idx]

            num_instances = len(instance_episodes)
            if num_instances == 0:
                continue

            num_seeds = max(1, num_instances // num_games)
            instances_per_seed = min(num_instances, num_games)

            xs_all = []
            ys_all = []

            # collapse seeds
            for seed in range(num_seeds):
                for instance in range(instances_per_seed):
                    episodes = instance_episodes[instance + seed * instances_per_seed]

                    for e in range(len(episodes)):
                        ep = episodes[e]

                        end_frame = int(ep["frame"])
                        reward = float(ep["score"])
                        game = int(ep["game"])

                        if game != g:
                            continue

                        if e == 0:
                            delta = end_frame
                        else:
                            delta = end_frame - int(episodes[e - 1]["frame"])

                        if delta <= 0:
                            continue

                        rr = reward / (delta / 3600.0)

                        xs_all.append(end_frame / x_scale)
                        ys_all.append(rr)

            if not xs_all:
                continue

            xs_all = np.asarray(xs_all)
            ys_all = np.asarray(ys_all)

            order = np.argsort(xs_all)
            xs_all = xs_all[order]
            ys_all = ys_all[order]

            bins = 100
            xmin, xmax = xs_all.min(), xs_all.max()
            bin_edges = np.linspace(xmin, xmax, bins + 1)

            bin_vals = [[] for _ in range(bins)]

            inds = np.searchsorted(bin_edges, xs_all, side='right') - 1
            for i, y in zip(inds, ys_all):
                if 0 <= i < bins:
                    bin_vals[i].append(y)

            bin_means = np.array([np.mean(v) if v else np.nan for v in bin_vals])
            valid = ~np.isnan(bin_means)

            if valid.sum() >= 1:
                x_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                x_centers = x_centers[valid]
                y_vals = bin_means[valid]

                if y_vals.size >= 10:
                    k = 5
                    smooth = np.convolve(y_vals, np.ones(k) / k, mode='valid')
                    smooth_x = x_centers[k - 1 :]
                else:
                    smooth = y_vals
                    smooth_x = x_centers
                ax.plot(
                    smooth_x,
                    smooth,
                    linewidth=2.5,
                    color=exp_colors[exp_idx % len(exp_colors)],
                    label=experiment_titles[exp_idx],
                )

        ax.legend(loc="upper left", frameon=False, fontsize=9)
        ax.set_title(game_names[g], fontsize=12)
        ax.set_xlabel(x_label, fontsize=10)
        ax.set_ylabel(y_label, fontsize=10)
        ax.tick_params(labelsize=9)

        ax.set_xticks(xticks)
        ax.set_xlim(0, max_frame_all_k)

    for i in range(num_games, len(axes)):
        axes[i].axis("off")

    fig.suptitle(" vs ".join(experiment_titles), fontsize=14, fontweight='semibold')

    plt.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.08, hspace=0.35, wspace=0.2)

    out_path = os.path.join(experiment_dirs[0], "analyze_multi_experiment.png")
    plt.savefig(out_path)
    plt.close(fig)

    print(f"plot output: {out_path}")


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
    experiment_instance_episodes = []
    experiment_num_seeds = None
    analysis_game_names = None

    for experiment_dir in experiment_dirs:
        if not os.path.isdir(experiment_dir):
            print(f"ERROR: experiment_dir not found: {experiment_dir}")
            sys.exit(1)

        raw_instance_episodes = []
        instance_frame_stats = []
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

            stats = read_frame_stats(frame_path, tail_pct=args.tail_pct)

            episode_path = os.path.join(inst_dir, "atari_episodes.i32")
            episodes = read_episodes(episode_path)

            games_path = os.path.join(inst_dir, "games.txt")
            if os.path.isfile(games_path):
                with open(games_path) as f:
                    games = [line.strip() for line in f if line.strip()]
            else:
                games = game_list

            raw_instance_episodes.append(episodes)
            instance_frame_stats.append(stats)
            instance_game_manifests.append(games)

        if not instance_frame_stats:
            print(f"ERROR: no valid instances found in {experiment_dir}")
            sys.exit(1)

        # 'shuffle_games' makes game indices instance-local because each instance may
        # have a differently ordered games.txt. Decode frame and episode indices to names
        # and normalize them here.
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

        # remap local game indices to the normalized analysis indices used across instances.
        instance_episodes = []
        for episodes, games in zip(raw_instance_episodes, instance_game_manifests):
            episodes = episodes.copy()
            names = []
            for raw_index in episodes["game"]:
                raw_index = int(raw_index)
                if raw_index < 0 or raw_index >= len(games):
                    print(f"ERROR: game index {raw_index} is not present in the manifest for {experiment_dir}")
                    sys.exit(1)
                names.append(games[raw_index])
            episodes["game"] = [game_name_to_index[name] for name in names]
            instance_episodes.append(episodes)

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

        if args.plot and num_cycles == 1:
            plot_single_cycle(experiment_dir, instance_episodes, game_names, num_seeds, instances_per_seed)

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

        experiment_instance_episodes.append(instance_episodes)

    if args.plot and num_cycles == 1 and len(experiment_dirs) > 1:
        plot_titles = [os.path.basename(os.path.normpath(experiment_dir)) for experiment_dir in experiment_dirs]
        plot_multi_experiment(experiment_dirs, plot_titles, experiment_instance_episodes, analysis_game_names)

    if args.tail_pct is not None:
        print(f"Rewards per minute (last {args.tail_pct * 100:.0f}% of run)")
    else:
        print("Rewards per minute")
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

            print(f"\ngeometric mean across {num_seeds} seeds:", end="")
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
            print(f"geometric mean across {num_seeds} seeds: {math.exp(total / num_seeds):.1f}")


if __name__ == "__main__":
    main()
