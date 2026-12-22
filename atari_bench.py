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
# Harness to run benchmarks on an atari agent
import argparse
import bisect
import importlib
import os
import pickle
import struct
import sys
import time
import zlib
from abc import ABC, abstractmethod
from datetime import timedelta
from typing import Any, Optional

import numpy as np

# Canonical Atari Benchmark game list (32 games).
#
# Construction rationale:
# - Start from the Atari-100k set.
# - Remove Pong, Boxing, and Private Eye due to negative score ranges
#   that are incompatible with geometric-mean aggregation.
# - Remove Freeway because many random seeds fail to obtain any reward within
#   400k frames.
# - Exclude games that can be played indefinitely (e.g., Atlantis) or that are
#   dominated by hard exploration with sparse early rewards (e.g., Montezuma’s
#   Revenge, Pitfall).
# - Exclude games with consistently negative reward dynamics (e.g., Double Dunk,
#   Enduro, Fishing Derby, Ice Hockey, Skiing, Surround, Tennis).
# - Add games with well-behaved learning curves drawn from Atari-57, Atari-100k,
#   the original DQN benchmark, and our physical Atari evaluations.
#
# The final list contains 32 games, enabling clean geometric-mean aggregation
# and convenient mapping to multi-GPU nodes while remaining representative of
# diverse Atari dynamics.

game_list = [
    "alien",
    "amidar",
    "assault",
    "asterix",
    "bank_heist",
    "battle_zone",
    "beam_rider",
    "berzerk",
    "bowling",
    "breakout",
    "centipede",
    "chopper_command",
    "crazy_climber",
    "defender",
    "demon_attack",
    "gopher",
    "hero",
    "jamesbond",
    "kangaroo",
    "krull",
    "kung_fu_master",
    "ms_pacman",
    "name_this_game",
    "phoenix",
    "qbert",
    "road_runner",
    "robotank",
    "seaquest",
    "space_invaders",
    "time_pilot",
    "up_n_down",
    "yars_revenge",
]


class BenchmarkAgent(ABC):
    """Abstract interface for Atari benchmark agents."""

    @abstractmethod
    def __init__(
        self,
        directory: str,
        seed: int,
        num_actions: int,
        total_frames: int,
        **kwargs: Any,
    ) -> None:
        """Initialize the agent."""

    @abstractmethod
    def frame(
        self,
        observation_rgb8: np.ndarray,
        reward: float,
        end_of_episode: int,
        *,
        eval_mode: bool = False,
        **kwargs: Any,
    ) -> int:
        """Process one environment frame and return an action index."""
        raise NotImplementedError("BenchmarkAgent.frame must be implemented by subclasses")

    @abstractmethod
    def save_model(self, filename: str) -> None:
        """Persist agent state to disk."""


# binary schema
FRAME_STRUCT = struct.Struct("<5iI")  # game, taken_action, raw_reward, done, agent_action, crc
EPISODE_STRUCT = struct.Struct("<3i")  # frame, score, game_index
STATE_HEADER_STRUCT = struct.Struct("<3i")  # frame, game_index, payload_len

# numpy views
FRAME_DTYPE = np.dtype(
    [
        ("game", np.int32),
        ("action", np.int32),
        ("reward", np.int32),
        ("done", np.int32),
        ("agent_action", np.int32),
        ("crc", np.uint32),
    ]
)

EPISODE_DTYPE = np.dtype(
    [
        ("frame", np.int32),
        ("score", np.int32),
        ("game", np.int32),
    ]
)

assert EPISODE_STRUCT.size == EPISODE_DTYPE.itemsize
assert FRAME_STRUCT.size == FRAME_DTYPE.itemsize


def read_frame_count(path):
    try:
        return os.path.getsize(path) // FRAME_STRUCT.size
    except FileNotFoundError:
        return 0


def read_frames(path):
    try:
        f = open(path, "rb")
    except FileNotFoundError:
        return np.empty(0, dtype=FRAME_DTYPE)

    with f:
        record_count = os.fstat(f.fileno()).st_size // FRAME_STRUCT.size
        if record_count == 0:
            return np.empty(0, dtype=FRAME_DTYPE)
        return np.fromfile(f, dtype=FRAME_DTYPE, count=record_count)


def read_episodes(path):
    try:
        f = open(path, "rb")
    except FileNotFoundError:
        return np.empty(0, dtype=EPISODE_DTYPE)

    with f:
        record_count = os.fstat(f.fileno()).st_size // EPISODE_STRUCT.size
        if record_count == 0:
            return np.empty(0, dtype=EPISODE_DTYPE)
        return np.fromfile(f, dtype=EPISODE_DTYPE, count=record_count)


def read_frame_stats(path, tail_frames=None, chunk_records=1_000_000):
    # tail_frames: keep only the last N frames of each game run
    if tail_frames is not None and tail_frames < 1:
        raise ValueError("tail_frames must be >= 1")

    try:
        f = open(path, "rb")
    except FileNotFoundError:
        return {}

    with f:
        record_count = os.fstat(f.fileno()).st_size // FRAME_STRUCT.size
        if record_count == 0:
            return {}

        totals = {}
        previous_obs_game = None
        previous_score_game = None
        cycle = -1
        start_index = 0
        open_key = None
        open_rewards = np.zeros(0, dtype=np.int64)
        open_frames = 0

        def close_run():
            if open_key is not None:
                totals[open_key]["reward"] += int(open_rewards.sum())
                totals[open_key]["frames"] += min(open_frames, tail_frames)

        while start_index < record_count:
            count = min(chunk_records, record_count - start_index)
            frames = np.fromfile(f, dtype=FRAME_DTYPE, count=count)

            obs_games = frames["game"]
            score_games = obs_games.copy()

            # FRAME.game is the game for the resulting observation. If the
            # first frame in this chunk switched games, its reward was produced
            # by the game at the end of the previous chunk.
            if previous_obs_game is not None and int(obs_games[0]) != previous_obs_game:
                if int(frames["done"][0]) <= 1:
                    raise RuntimeError(f"game changed without reset boundary at frame {start_index}")
                score_games[0] = previous_obs_game

            # Handle game switches within this chunk the same way.
            switch_frames = np.flatnonzero(obs_games[1:] != obs_games[:-1]) + 1
            if len(switch_frames):
                invalid = switch_frames[frames["done"][switch_frames] <= 1]
                if len(invalid):
                    raise RuntimeError(f"game changed without reset boundary at frame {start_index + int(invalid[0])}")
                score_games[switch_frames] = obs_games[switch_frames - 1]

            # Each change in score_game starts a new game/cycle run.
            run_starts = np.concatenate(([0], np.flatnonzero(score_games[1:] != score_games[:-1]) + 1))
            run_ends = np.concatenate((run_starts[1:], [len(frames)]))

            for local_start, local_end in zip(run_starts, run_ends):
                game = int(score_games[local_start])
                if game != previous_score_game:
                    cycle += 1
                    previous_score_game = game

                key = (game, cycle)
                if key not in totals:
                    totals[key] = {"reward": 0, "frames": 0}

                if tail_frames is not None:
                    if key != open_key:
                        close_run()
                        open_key, open_rewards, open_frames = key, np.zeros(0, dtype=np.int64), 0
                    open_rewards = np.concatenate((open_rewards, frames["reward"][local_start:local_end]))[
                        -tail_frames:
                    ]
                    open_frames += int(local_end - local_start)
                    continue

                totals[key]["reward"] += int(frames["reward"][local_start:local_end].sum(dtype=np.int64))
                totals[key]["frames"] += local_end - local_start

            previous_obs_game = int(obs_games[-1])
            start_index += len(frames)

        if tail_frames is not None:
            close_run()

    return totals


def typed_value(s):
    try:
        _ = int(s)
        # If int() succeeds, check that float would not change it
        if '.' in s or 'e' in s.lower():
            return float(s)
        return int(s)
    except ValueError:
        try:
            float_val = float(s)
            return float_val
        except ValueError:
            return s


def main(argv):
    from ale_py import Action, ALEInterface, LoggerMode, roms

    parser = argparse.ArgumentParser(description="Atari benchmark for reinforcement learning agents")
    parser.add_argument("module_name", type=str, help="agent module")
    parser.add_argument(
        "--instance_id",
        type=int,
        default=0,
        help="instance index, determines the starting game index unless --game or --start_game is set",
    )
    parser.add_argument(
        "--instance_dir",
        type=str,
        default="atari_results/debug/0",
        help="working directory for this benchmark instance (must include instance id)",
    )

    # benchmark control
    parser.add_argument("--seed_base", type=int, default=0, help="base offset added to the instance seed")
    parser.add_argument("--game", type=str, default=None, help="run a single fixed game")
    parser.add_argument(
        "--reduce_action_set",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="0=legal, 1=minimal, 2=minimal with additional restrictions; multi-game runs require compatible action sets",
    )
    parser.add_argument(
        "--sticky",
        type=float,
        default=0.25,
        help="probability that the benchmark repeats the previously executed action instead of executing the agent's newly requested action",
    )
    parser.add_argument("--cycles", type=int, default=1, help="number of sequential game cycles to run")
    parser.add_argument("--cycle_frames", type=int, default=400_000, help="number of 60 FPS frames per game cycle")
    parser.add_argument(
        "--cycle_games",
        nargs="+",
        default=None,
        help="ordered game pool to cycle through instead of the full benchmark game list",
    )
    parser.add_argument(
        "--start_game",
        type=str,
        default=None,
        help="start every instance at this game instead of rotating the starting game by instance_id",
    )
    parser.add_argument(
        "--shuffle_games",
        type=int,
        default=0,
        help="if 1, deterministically shuffle the game pool independently for each instance",
    )
    parser.add_argument(
        "--sparse", type=int, default=0, help="if 1, defer rewards until loss of life or end of episode"
    )
    # "Revisiting the ALE" recommends a max episode length of 18,000 frames (five minutes at 60 FPS),
    # which can cut short valid high-performing games. "Is Deep Reinforcement Learning Really Superhuman on Atari?"
    # https://arxiv.org/pdf/1908.04683 instead recommends an 18k-frame limit without reward.
    parser.add_argument(
        "--max_frames_without_reward",
        type=int,
        default=18_000,
        help="terminate an episode after this many consecutive frames without reward",
    )
    parser.add_argument("--save_model", type=int, default=0, help="if 1, save the agent after training")
    parser.add_argument(
        "--eval_episodes", type=int, default=0, help="number of evaluation episodes to run per game after training"
    )

    args, agent_argv = parser.parse_known_args(argv[1:])

    assert args.instance_id >= 0

    os.makedirs(args.instance_dir, exist_ok=True)

    experiment_dir = os.path.dirname(os.path.normpath(args.instance_dir))
    experiment = f"{os.path.basename(experiment_dir)}/{args.instance_id}:"

    module_name = args.module_name
    reduce_action_set = args.reduce_action_set
    cycles = args.cycles
    total_frames = args.cycle_frames * cycles
    max_frames_without_reward = args.max_frames_without_reward
    seed = args.instance_id + args.seed_base

    if args.cycle_games is not None:
        for game in list(args.cycle_games):
            game_path = roms.get_rom_path(game)
            if game_path is None:
                parser.error(f'unknown or unavailable game in --cycle_games "{game}"')

    # Use the explicitly requested ordered cycle list, or the full benchmark game list by default.
    active_games = list(args.cycle_games) if args.cycle_games is not None else list(game_list)

    # per-instance random order: seed the permutation with instance_id so each instance sees a distinct order
    if args.shuffle_games:
        perm = np.random.default_rng(seed).permutation(len(active_games))
        active_games = [active_games[i] for i in perm]

    fixed_game = None
    fixed_game_name = None
    game_manifest = list(active_games)

    if args.game is not None:
        fixed_game_name = args.game
        try:
            fixed_game = game_manifest.index(args.game)
        except ValueError:
            game_path = roms.get_rom_path(args.game)
            if game_path is None:
                parser.error(f'unknown or unavailable game in --game "{args.game}"')

            print(f'game "{args.game}" not in benchmark list, running anyway')
            game_manifest.append(args.game)
            fixed_game = len(game_manifest) - 1

    # Record the game-index mapping used by the binary logs. For a fixed game
    # outside the active pool, append it so downstream tools can resolve its index.
    with open(os.path.join(args.instance_dir, 'games.txt'), 'w') as fh:
        fh.write('\n'.join(game_manifest) + '\n')

    # fixed start-game: every instance begins the cycle here (no per-instance rotation)
    if args.start_game is not None:
        try:
            start_offset = active_games.index(args.start_game)
        except ValueError:
            parser.error(f'--start_game "{args.start_game}" is not in the active game cycle')
    else:
        start_offset = None

    def _select_game(cycle):
        if fixed_game is not None:
            return fixed_game, fixed_game_name

        if start_offset is not None:
            offset = start_offset
        elif args.shuffle_games:
            offset = 0  # the permutation already sets the order. start at its index 0
        else:
            offset = args.instance_id
        idx = (cycle + offset) % len(active_games)
        return idx, active_games[idx]

    # Convert arguments not recognized by the benchmark parser into keyword
    # arguments for Agent(**agent_args). Since the agent interface is keyword-based,
    # passthrough arguments are expected as scalar --key value pairs.
    # Multi-value arguments and valueless flags are not supported.
    if len(agent_argv) % 2:
        parser.error("agent arguments must be --key value pairs")

    agent_args = {}
    for i in range(0, len(agent_argv) - 1, 2):
        if agent_argv[i].startswith('--'):
            key = agent_argv[i].lstrip('--')
            value = agent_argv[i + 1]
            agent_args[key] = typed_value(value)
    print(f'agent_args: {agent_args}')

    start_time = time.time()

    ale = ALEInterface()
    ale.setLoggerMode(LoggerMode.Error)
    ale.setInt('random_seed', 0)

    # Emulate sticky actions locally so actions sent to ALE can be deterministically
    # replayed. Use a dedicated RNG so sticky actions are independent of agent RNG use.
    # (ALE repeat_action_probability is disabled for determinism.)
    ale.setFloat('repeat_action_probability', 0.0)
    sticky_rng = np.random.RandomState(0)

    # start the first game
    cycle = 0

    game_index, game = _select_game(cycle)

    game_path = roms.get_rom_path(game)
    print(f'loading {game}')
    ale.loadROM(game_path)
    ale.reset_game()
    previous_lives = ale.lives()

    playing_game_index = game_index

    # The agent action space is fixed when the first game is loaded and is not
    # changed when cycling between games. Multi-game runs therefore require an
    # action-set mode that is compatible across all games in the cycle.
    if reduce_action_set == 0:
        action_set = [a.value for a in ale.getLegalActionSet()]
    else:
        # optionally apply more restrictions to the action set, since the ALE minimal action set isn't really minimal
        if reduce_action_set == 2 and (game == 'ms_pacman' or game == 'qbert'):
            action_set = [Action.UP.value, Action.DOWN.value, Action.LEFT.value, Action.RIGHT.value]
        else:
            action_set = [a.value for a in ale.getMinimalActionSet()]
    num_actions = len(action_set)

    # create the agent to test
    agent = importlib.import_module(module_name).Agent(args.instance_dir, seed, num_actions, total_frames, **agent_args)

    # buffer binary logs to avoid a write syscall on every emulator frame.
    # frame data is flushed periodically for live readers and state/episode data
    # is flushed when a new record is written.
    IO_BUFFER_SIZE = 1024 * 1024
    LIVE_FLUSH_FRAMES = 256

    f_states = open(f'{args.instance_dir}/atari_states.bin', 'wb', buffering=IO_BUFFER_SIZE)
    f_frames = open(f'{args.instance_dir}/atari_frames.i32', 'wb', buffering=IO_BUFFER_SIZE)
    f_episodes = open(f'{args.instance_dir}/atari_episodes.i32', 'wb', buffering=IO_BUFFER_SIZE)

    episode_game_index = []
    episode_scores = []

    # reporting the frame rate per episode is useful
    episode_start_frame = 0
    episode_start_frame_time = time.time()

    running_episode_score = 0
    sparse_reward = 0
    frames_without_reward = 0
    total_game_rewards = 0
    taken_action = int(action_set[0])
    agent_action = 0  # until a policy can be evaluated on observations

    cycle = 0
    game_start_frame = 0

    # save the initial ALE state for replay before the first action
    ale_state = ale.cloneState()
    buf = pickle.dumps(ale_state, protocol=pickle.HIGHEST_PROTOCOL)
    f_states.write(STATE_HEADER_STRUCT.pack(0, playing_game_index, len(buf)))
    f_states.write(buf)
    f_states.flush()

    # test!
    for frame in range(total_frames):
        end_of_episode = 0

        # emulate sticky actions, discard the change in action 25% (default) of the time
        if sticky_rng.random_sample() >= args.sticky:
            taken_action = agent_action
        reward = ale.act(taken_action)
        running_episode_score += reward
        sparse_reward += reward

        if reward != 0:
            frames_without_reward = 0
        else:
            frames_without_reward += 1

        # frame is zero-based, so frame + 1 is the number of frames completed.
        next_frame = frame + 1
        switching_game = (next_frame % args.cycle_frames == 0) and (next_frame < total_frames)

        current_lives = ale.lives()

        # Some games (e.g. amidar) can report 0 lives immediately after reset
        # and initialize the actual life count after play begins. Track increases
        # as well as decreases so subsequent life losses are detected correctly.
        life_lost = current_lives < previous_lives
        previous_lives = current_lives

        if switching_game:
            # select the next game now, but do not load it until the current game's
            # state and final partial episode have been recorded below.
            cycle = next_frame // args.cycle_frames
            next_game_index, next_game = _select_game(cycle)
            end_of_episode = 3  # terminated without game over
        elif ale.game_over():
            end_of_episode = 2  # game over
        elif life_lost:
            end_of_episode = 1  # loss of life
        elif frames_without_reward >= max_frames_without_reward:
            end_of_episode = 3  # terminated without game over
            print(f'terminated at {frames_without_reward} frames without reward')

        if end_of_episode > 1:
            total_game_rewards += running_episode_score
            episode_scores.append(running_episode_score)
            running_episode_score = 0
            episode_game_index.append(playing_game_index)

            # calculate step speed
            now = time.time()
            frames = next_frame - episode_start_frame
            frames_per_second = frames / (now - episode_start_frame_time)
            episode_start_frame_time = now

            # average over the last ten episodes unless they are part of a different cycle
            total = 0
            count = 0
            for i in range(10):
                if i >= len(episode_game_index) or episode_game_index[-1 - i] != playing_game_index:
                    break
                total += episode_scores[-1 - i]
                count += 1
            avg = total / count

            # average score-per-minute on this game (3600 frames @ 60 Hz)
            avg_per_min = 3600 * total_game_rewards / max(1, next_frame - game_start_frame)

            print(
                f'{experiment}:{game} frame:{next_frame:7} {frames_per_second:4.0f}/s ep: {len(episode_scores) - 1:3},{frames:5}={int(episode_scores[-1]):5} ep_avg:{avg:7.1f} min_avg:{avg_per_min:6.1f}'
            )

            f_episodes.write(
                EPISODE_STRUCT.pack(
                    next_frame,
                    episode_scores[-1],
                    episode_game_index[-1],
                )
            )
            f_episodes.flush()

            if switching_game:
                # start the new game now that the previous game is accounted for
                game_index, game = next_game_index, next_game
                game_path = roms.get_rom_path(game)
                print(f'loading {game}')
                ale.loadROM(game_path)
                total_game_rewards = 0
                game_start_frame = next_frame

            ale.reset_game()
            previous_lives = ale.lives()
            episode_start_frame = next_frame
            frames_without_reward = 0
            playing_game_index = game_index

        # State N is the ALE state immediately before action N. At a reset
        # boundary, this is therefore the post-reset state for the next frame.
        if (next_frame % 1000) == 0 or end_of_episode > 1:
            ale_state = ale.cloneState()
            buf = pickle.dumps(ale_state, protocol=pickle.HIGHEST_PROTOCOL)
            f_states.write(STATE_HEADER_STRUCT.pack(next_frame, playing_game_index, len(buf)))
            f_states.write(buf)
            f_states.flush()

        agent_reward = reward

        # sparse rewards are only delivered on loss of life / end of episode,
        # making the RL task much harder.
        if args.sparse:
            if end_of_episode:
                agent_reward = sparse_reward
                sparse_reward = 0
            else:
                agent_reward = 0

        # end_of_episode=0/1: result of the action above
        # end_of_episode=2/3: immediate post-reset observation
        rgb = ale.getScreenRGB()

        # let the agent process the data from the simulator
        agent_action_index = agent.frame(rgb, agent_reward, end_of_episode)
        agent_action = int(action_set[agent_action_index])

        f_frames.write(
            FRAME_STRUCT.pack(
                game_index,
                taken_action,
                reward,
                end_of_episode,
                agent_action,
                zlib.crc32(rgb.tobytes()) & 0xFFFFFFFF,
            )
        )

        if (next_frame % LIVE_FLUSH_FRAMES) == 0:
            f_frames.flush()

    # write the final partial episode, unless the final ALE step already ended it
    if episode_start_frame < total_frames:
        f_episodes.write(
            EPISODE_STRUCT.pack(
                total_frames,
                running_episode_score,
                game_index,
            )
        )

    f_states.close()
    f_frames.close()
    f_episodes.close()

    if args.save_model:
        filename = f'{args.instance_dir}/final.model'
        print('writing ' + filename)
        agent.save_model(filename)

    if args.eval_episodes > 0:
        import json

        print("--- Starting Evaluation Episodes ---")
        eval_results = {}

        if fixed_game is not None:
            eval_games = [args.game]
        else:
            eval_games = []
            num_cycles = total_frames // args.cycle_frames

            for cycle in range(num_cycles):
                _, game = _select_game(cycle)

                if game not in eval_games:
                    eval_games.append(game)

        ale.setInt("random_seed", 0)

        for game in eval_games:
            print(f"eval loading {game}")

            game_path = roms.get_rom_path(game)
            ale.loadROM(game_path)

            ale.reset_game()
            previous_lives = ale.lives()

            agent_action = 0

            scores = []

            for episode in range(args.eval_episodes):
                eval_seed = seed + episode

                running_episode_score = 0
                sparse_reward = 0
                frames_without_reward = 0

                sticky_rng = np.random.RandomState(eval_seed)
                taken_action = agent_action

                frame = 0
                while True:
                    if sticky_rng.random_sample() >= args.sticky:
                        taken_action = agent_action

                    reward = ale.act(taken_action)
                    frame += 1
                    running_episode_score += reward
                    sparse_reward += reward

                    if reward != 0:
                        frames_without_reward = 0
                    else:
                        frames_without_reward += 1

                    # inspect the ALE state produced by the action above
                    end_of_episode = 0

                    # Some games (e.g. Amidar) can report 0 lives immediately after reset
                    # and initialize the actual life count after play begins. Track increases
                    # as well as decreases so subsequent life losses are detected correctly.
                    current_lives = ale.lives()
                    life_lost = current_lives < previous_lives
                    previous_lives = current_lives

                    if ale.game_over():
                        end_of_episode = 2
                    elif life_lost:
                        end_of_episode = 1
                    elif frames_without_reward >= max_frames_without_reward:
                        end_of_episode = 3

                    # this evaluation episode is complete. Record it and move on
                    # to the next independent episode.
                    if end_of_episode > 1:
                        scores.append(running_episode_score)
                        print(
                            f"eval {game} ep {episode + 1}/{args.eval_episodes}: "
                            f"frames={frame} score={running_episode_score}"
                        )
                        ale.reset_game()
                        previous_lives = ale.lives()

                    agent_reward = reward

                    # sparse rewards are only delivered on loss of life / end of episode,
                    # making the RL task much harder.
                    if args.sparse:
                        if end_of_episode:
                            agent_reward = sparse_reward
                            sparse_reward = 0
                        else:
                            agent_reward = 0

                    rgb = ale.getScreenRGB()
                    agent_action_index = agent.frame(
                        rgb,
                        agent_reward,
                        end_of_episode,
                        eval_mode=True,
                    )
                    agent_action = int(action_set[agent_action_index])

                    if end_of_episode > 1:
                        break

            mean_score = sum(scores) / len(scores)
            min_score = min(scores)
            max_score = max(scores)

            eval_results[game] = {
                "scores": scores,
                "mean": mean_score,
                "min": min_score,
                "max": max_score,
                "episodes": len(scores),
            }

            print(f"eval {game}: episodes={len(scores)} " f"mean={mean_score:.1f} min={min_score} max={max_score}")

        eval_file = f"{args.instance_dir}/atari_eval_results.json"
        with open(eval_file, "w") as f:
            json.dump(eval_results, f, indent=4)

        print(f"wrote {eval_file}")

    end_time = time.time()
    elapsed = timedelta(seconds=end_time - start_time)
    print(f'completed in {elapsed}')


if __name__ == '__main__':
    main(sys.argv)
