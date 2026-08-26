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

import importlib.resources as pkg_resources
import inspect
import os
import pickle
import random
import types

# these must be set before importing JAX/jaxlib.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.8")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=2")

import cv2
import gin
import jax
import numpy as np
import tensorflow as tf  # needed for save_model
from absl import logging

# assumes dopamine has been added to the PYTHONPATH
from dopamine.jax.agents.dqn import dqn_agent as jax_dqn_agent
from dopamine.jax.agents.full_rainbow import full_rainbow_agent
from dopamine.jax.agents.implicit_quantile import implicit_quantile_agent as jax_implicit_quantile_agent
from dopamine.jax.agents.ppo import ppo_agent
from dopamine.jax.agents.quantile import quantile_agent as jax_quantile_agent
from dopamine.jax.agents.rainbow import rainbow_agent as jax_rainbow_agent
from dopamine.labs.atari_100k import atari_100k_rainbow_agent, spr_agent

from atari_bench import BenchmarkAgent

CLASSIC_AGENTS = {
    "dqn",
    "rainbow",
    "full_rainbow",
    "quantile",
    "implicit_quantile",
    "ppo",
}

ATARI100K_AGENTS = {
    "der",
    "drq",
    "drq_eps",
    "otr",
    "spr",
}

SUPPORTED_AGENTS = CLASSIC_AGENTS | ATARI100K_AGENTS


def _create_agent(agent_name, num_actions, seed, summary_writer=None):
    if agent_name == 'dqn':
        return jax_dqn_agent.JaxDQNAgent(num_actions=num_actions, seed=seed, summary_writer=summary_writer)
    elif agent_name == 'quantile':
        return jax_quantile_agent.JaxQuantileAgent(num_actions=num_actions, seed=seed, summary_writer=summary_writer)
    elif agent_name == 'rainbow':
        return jax_rainbow_agent.JaxRainbowAgent(num_actions=num_actions, seed=seed, summary_writer=summary_writer)
    elif agent_name == 'full_rainbow':
        return full_rainbow_agent.JaxFullRainbowAgent(num_actions=num_actions, seed=seed, summary_writer=summary_writer)
    elif agent_name == 'implicit_quantile':
        return jax_implicit_quantile_agent.JaxImplicitQuantileAgent(
            num_actions=num_actions, seed=seed, summary_writer=summary_writer
        )
    elif agent_name in ['der', 'drq', 'drq_eps', 'otr']:
        return atari_100k_rainbow_agent.Atari100kRainbowAgent(
            num_actions=num_actions,
            seed=seed,
            summary_writer=summary_writer,
        )
    elif agent_name == 'spr':
        return spr_agent.SPRAgent(
            num_actions=num_actions,
            seed=seed,
            summary_writer=summary_writer,
        )
    elif agent_name == 'ppo':
        import dopamine.jax.agents.ppo.ppo_agent as ppo_agent
        import dopamine.jax.networks as networks
        from dopamine.tf.agents.dqn import dqn_agent

        # PPO forwards action_limits to the Discrete network
        # which does not accept that param.
        def _ppo_discrete_network(action_shape, action_limits=None):
            del action_limits
            return networks.PPODiscreteActorCriticNetwork(
                action_shape=action_shape,
            )

        # Dopamine discrete PPO reduces scalar sampled actions to a 0-D value,
        # then tries to enumerate it for logging. Keep the result at least 1-D.
        import jax.numpy as jnp

        class _PPOJnpProxy:
            def __getattr__(self, name):
                return getattr(jnp, name)

            @staticmethod
            def mean(x, axis=None, *args, **kwargs):
                out = jnp.mean(x, axis=axis, *args, **kwargs)
                # Dopamine PPO's diagnostic sampled_actions is scalar for a
                # discrete policy. train() later enumerates it, so preserve a
                # length-1 dimension for that case.
                if axis == 0 and getattr(x, "ndim", None) == 1 and np.issubdtype(x.dtype, np.integer):
                    return jnp.atleast_1d(out)
                return out

        ppo_agent.jnp = _PPOJnpProxy()

        return ppo_agent.PPOAgent(
            action_shape=num_actions,
            seed=seed,
            observation_shape=dqn_agent.NATURE_DQN_OBSERVATION_SHAPE,
            stack_size=dqn_agent.NATURE_DQN_STACK_SIZE,
            action_limits=None,
            network=_ppo_discrete_network,
            summary_writer=summary_writer,
        )
    else:
        raise ValueError(f'Unknown agent: {agent_name}')


def _get_gin_path(agent_name):
    if agent_name in ATARI100K_AGENTS:
        # gin config names for 100k agents
        ATARI100K_CONFIG_MAP = {
            "der": "DER",
            "drq": "DrQ",
            "drq_eps": "DrQ_eps",
            "otr": "OTRainbow",
            "spr": "SPR",
        }
        pkg = "dopamine.labs.atari_100k.configs"
        filename = f"{ATARI100K_CONFIG_MAP[agent_name]}.gin"
    else:
        pkg = f"dopamine.jax.agents.{agent_name}.configs"
        if agent_name == "ppo":
            filename = f"{agent_name}_atari.gin"
        else:
            filename = f"{agent_name}.gin"

    return pkg_resources.files(pkg).joinpath(filename)


class Agent(BenchmarkAgent):
    def __init__(self, data_dir, seed, num_actions, total_frames, **kwargs):
        # set up absl logging
        logging.set_verbosity(logging.INFO)

        tf.random.set_seed(seed)
        random.seed(seed)

        print(f"visible_gpus={jax.devices()}")

        self.num_actions = num_actions

        self.extra_args = kwargs
        print(f"kwargs: {self.extra_args}")

        agent_name = kwargs.get("agent_name", "dqn").lower()
        if agent_name not in SUPPORTED_AGENTS:
            raise ValueError(
                f"Unsupported agent '{agent_name}'. "
                f"Supported agents:\n"
                f"  classic: {sorted(CLASSIC_AGENTS)}\n"
                f"  atari100k: {sorted(ATARI100K_AGENTS)}"
            )

        gin_config_path = str(_get_gin_path(agent_name))

        assert not gin.config_is_locked(), "Gin config is already locked!"
        # ensures gin bindings for Atari100k agents are registered
        import dopamine.labs.atari_100k.eval_run_experiment

        print(f"Loading gin config: {gin_config_path}")
        gin.parse_config_file(gin_config_path)
        print("full gin:")
        print(gin.config_str())
        print("operative gin:")
        print(gin.operative_config_str())

        # dqn_agent init overrides _replay_scheme to "uniform" and immediately
        # calls self._build_replay_buffer, which prevents derived classes which
        # rely on 'prioritized' replay from constructing properly.
        # In order to allow for replay_scheme='prioritized', patch dqn_agent init.
        import dopamine.jax.agents.dqn.dqn_agent as dqn_agent

        _orig_init = dqn_agent.JaxDQNAgent.__init__

        def patched_init(self, *args, **kwargs):
            # capture intended scheme (set by subclass before super())
            intended_scheme = getattr(self, "_replay_scheme", None)

            _orig_init(self, *args, **kwargs)

            # if subclass specifies prioritized, ensure prioritized
            if intended_scheme is not None and intended_scheme != self._replay_scheme:
                self._replay_scheme = intended_scheme

                # rebuild replay buffer with correct scheme
                if hasattr(self, "_build_replay_buffer"):
                    self._replay = self._build_replay_buffer()

                print(
                    "_replay_scheme:",
                    getattr(self, "_replay_scheme", None),
                    type(getattr(self, "_replay_scheme", None)),
                )
                print("replay type:", type(self._replay))

        dqn_agent.JaxDQNAgent.__init__ = patched_init

        self.agent = _create_agent(agent_name, num_actions, seed=seed, summary_writer=data_dir)
        print(type(self.agent))
        if agent_name == "spr":
            self._patch_spr_agent(self.agent)

        if agent_name == "ppo":
            self._frame_impl = self._frame_ppo
        elif agent_name in ATARI100K_AGENTS:
            self._frame_impl = self._frame_atari100k
        else:
            self._frame_impl = self._frame_classic

        assert self.agent.eval_mode is False

        self.frame_skip = 4  # gin.query_parameter("AtariPreprocessing.frame_skip")
        self.screen_size = 84  # gin.query_parameter("AtariPreprocessing.screen_size")
        self.clip_rewards = True  # NOTE: only false in sac configs, set at the runner level where it defaults to True

        try:
            self.terminal_on_life_loss = gin.query_parameter('AtariPreprocessing.terminal_on_life_loss')
        except ValueError:
            print("AtariPreprocessing.terminal_on_life_loss not found. Defaulting to False")
            self.terminal_on_life_loss = False

        try:
            self.use_ppo_preprocessing = gin.query_parameter('atari_lib.create_atari_environment.use_ppo_preprocessing')
        except ValueError:
            self.use_ppo_preprocessing = False

        self.ppo_life_lost = False

        print(f"frame_skip={self.frame_skip}")
        print(f"screen_size={self.screen_size}")
        print(f"clip_rewards={self.clip_rewards}")
        print(f"terminal_on_life_loss={self.terminal_on_life_loss}")
        print(f"use_ppo_processing={self.use_ppo_preprocessing}")

        self.frame_count = 0
        self.frames_in_repeat = 0
        self.last_action = 0
        self.accum_reward = 0.0
        # holds last two raw RGB observations
        self.frame_buffer = []
        self.initialized = False

    # end_of_episode:
    # 0 = normal
    # 1 = life loss
    # 2 = game over
    # 3 = forced reset (cycle / max_frames_without_reward)
    def frame(self, observation_rgb8, reward, end_of_episode, eval_mode=False, **kwargs):
        if eval_mode != self.agent.eval_mode:
            print(f"dopamine: setting eval_mode={eval_mode}")
            self.agent.eval_mode = eval_mode

        return self._frame_impl(observation_rgb8, reward, end_of_episode)

    def _frame_ppo(self, observation_rgb8, reward, end_of_episode):
        self.frame_count += 1
        self.frames_in_repeat += 1
        self.accum_reward += reward

        # the old episode ends immediately, even if the 4-frame repeat was short.
        if end_of_episode in (2, 3):
            # observation_rgb8 is the benchmark's immediate post-reset observation
            processed_obs = self._preprocess_frame(observation_rgb8, np.zeros_like(observation_rgb8))
            reward_clipped = np.clip(self.accum_reward, -1, 1) if self.clip_rewards else self.accum_reward

            if not self.initialized:
                # no policy action has been issued yet, so there is no previous
                # PPO transition to terminate.
                action = self.agent.begin_episode(processed_obs)
                self.initialized = True
            else:
                self.agent.end_episode(reward_clipped, terminal=(end_of_episode == 2))
                action = self.agent.begin_episode(processed_obs)

            self.last_action = int(np.asarray(action).item())
            self.frame_buffer = []
            self.accum_reward = 0.0
            self.frames_in_repeat = 0
            self.ppo_life_lost = False
            return self.last_action

        # EpisodicLifeEnv wraps MaxAndSkipEnv in Dopamine PPO. Therefore a life
        # loss does not interrupt the current 4-frame action repeat. Remember it
        # and turn it into an agent episode boundary when the repeat completes.
        if end_of_episode == 1:
            self.ppo_life_lost = True

        self.frame_buffer.append(observation_rgb8)
        if len(self.frame_buffer) > 2:
            self.frame_buffer.pop(0)

        # MaxAndSkipEnv repeats the selected action for four ALE frames.
        if self.frames_in_repeat < self.frame_skip:
            return self.last_action

        processed_obs = self._preprocess_frame(self.frame_buffer[0], self.frame_buffer[1])
        reward_clipped = np.clip(self.accum_reward, -1, 1) if self.clip_rewards else self.accum_reward

        if not self.initialized:
            action = self.agent.begin_episode(processed_obs)
            self.initialized = True
        elif self.ppo_life_lost:
            # Dopamine PPO uses EpisodicLifeEnv, so life loss is an agent-terminal
            # boundary even though ALE itself is not reset.
            self.agent.end_episode(reward_clipped, terminal=True)
            action = self.agent.begin_episode(processed_obs)
        else:
            action = self.agent.step(reward_clipped, processed_obs)

        self.last_action = int(np.asarray(action).item())
        self.frame_buffer = []
        self.accum_reward = 0.0
        self.frames_in_repeat = 0
        self.ppo_life_lost = False

        return self.last_action

    def _frame_classic(self, observation_rgb8, reward, end_of_episode):
        self.frame_count += 1
        self.frames_in_repeat += 1
        self.accum_reward += reward

        obs_gray = cv2.cvtColor(observation_rgb8, cv2.COLOR_RGB2GRAY)

        if end_of_episode in (2, 3):
            # observation_rgb8 is the benchmark's immediate post-reset observation
            # zero the second buffer on episode end to prevent stale pooling
            self.frame_buffer = [obs_gray, np.zeros_like(obs_gray)]
        else:
            self.frame_buffer.append(obs_gray)
            if len(self.frame_buffer) > 2:
                self.frame_buffer.pop(0)

        # wait until we have 2 frames to preprocess for max-pooling
        if len(self.frame_buffer) < 2:
            return self.last_action

        # only update agent every frame_skip frames, unless this repeat ended early
        force_boundary = end_of_episode in (2, 3) or (end_of_episode == 1 and self.terminal_on_life_loss)
        if self.frames_in_repeat < self.frame_skip and not force_boundary:
            return self.last_action

        processed_obs = self._preprocess_frame(self.frame_buffer[0], self.frame_buffer[1])

        reward_clipped = np.clip(self.accum_reward, -1, 1) if self.clip_rewards else self.accum_reward

        is_terminal = (end_of_episode == 1 and self.terminal_on_life_loss) or (end_of_episode == 2)
        if not self.initialized:
            self.last_action = self.agent.begin_episode(processed_obs)
            self.initialized = True

        elif end_of_episode == 1 and self.terminal_on_life_loss:
            self.agent.end_episode(reward_clipped, terminal=is_terminal)
            self.last_action = self.agent.begin_episode(processed_obs)

        elif end_of_episode in (2, 3):
            self.agent.end_episode(reward_clipped, terminal=is_terminal)
            self.last_action = self.agent.begin_episode(processed_obs)
        else:
            self.last_action = self.agent.step(reward_clipped, processed_obs)

        self.accum_reward = 0
        self.frames_in_repeat = 0

        return self.last_action

    def _frame_atari100k(self, observation_rgb8, reward, end_of_episode):
        self.frame_count += 1
        self.frames_in_repeat += 1
        self.accum_reward += reward

        # store latest frame for pooling
        obs_gray = cv2.cvtColor(observation_rgb8, cv2.COLOR_RGB2GRAY)
        if end_of_episode in (2, 3):
            # zero the second buffer on episode end to prevent stale pooling
            self.frame_buffer = [obs_gray, np.zeros_like(obs_gray)]
        else:
            self.frame_buffer.append(obs_gray)
            if len(self.frame_buffer) > 2:
                self.frame_buffer.pop(0)

        # wait until we have 2 frames to preprocess
        if len(self.frame_buffer) < 2:
            return self.last_action

        processed_obs = self._preprocess_frame(self.frame_buffer[0], self.frame_buffer[1])
        # add batch dimension
        processed_obs = processed_obs[None, ...]

        # only update agent every frame_skip frames, unless this repeat ended early
        force_boundary = end_of_episode in (2, 3) or (end_of_episode == 1 and self.terminal_on_life_loss)
        if self.frames_in_repeat < self.frame_skip and not force_boundary:
            return self.last_action

        # lazy initialize so the internal obs dimension is correct
        if not self.initialized:
            self.agent.reset_all(processed_obs)
            self.initialized = True
            self.last_action = int(self.agent.step()[0])
            self.accum_reward = 0
            self.frames_in_repeat = 0
            return self.last_action

        reward_clipped = np.clip(self.accum_reward, -1, 1) if self.clip_rewards else self.accum_reward
        is_terminal = (end_of_episode == 1 and self.terminal_on_life_loss) or (end_of_episode == 2)

        # Dopamine resets agent state before recording the first observation of
        # the new trajectory.
        if end_of_episode in (2, 3) or (end_of_episode == 1 and self.terminal_on_life_loss):
            self.agent.reset_one(env_id=0)

        # log transition to agent
        self.agent.log_transition(
            observation=processed_obs,
            action=np.array([self.last_action], dtype=np.int32),
            reward=np.array([reward_clipped], dtype=np.float32),
            terminal=np.array([is_terminal], dtype=np.uint8),
            episode_end=np.array(
                [end_of_episode in (2, 3)], dtype=np.uint8
            ),  # episode_end = set when game_over or max_steps_per_episode
        )

        self.last_action = int(self.agent.step()[0])
        self.accum_reward = 0
        self.frames_in_repeat = 0

        return self.last_action

    def _patch_spr_agent(self, agent):
        # SPRAgent still uses the legacy subsequence replay buffer, while
        # Atari100kRainbowAgent._store_transition() now targets the newer replay
        # API. Adapt transition insertion to the legacy buffer interface.
        def _store_transition(
            self,
            last_observation,
            action,
            reward,
            is_terminal,
            *args,
            priority=None,
            episode_end=False,
        ):
            is_prioritized = hasattr(self._replay, "sum_tree") or self._replay.__class__.__name__.startswith(
                "Prioritized"
            )

            if is_prioritized and priority is None:
                batch_size = last_observation.shape[0]
                priority = np.ones((batch_size,), dtype=np.float32)

                if self._replay_scheme != "uniform":
                    try:
                        priority *= self._replay.sum_tree.max_recorded_priority
                    except Exception:
                        pass  # fallback 1.0

            if not self.eval_mode:
                self._replay.add(
                    last_observation,
                    action,
                    reward,
                    is_terminal,
                    *args,
                    priority=priority,
                    episode_end=episode_end,
                )

        # bind method to instance
        agent._store_transition = types.MethodType(_store_transition, agent)

    def _preprocess_frame(self, frame1, frame2):
        if self.use_ppo_preprocessing:
            # PPO preprocessing: MaxAndSkipEnv -> ResizeObservation -> GrayScaleObservation
            pooled = np.maximum(frame1, frame2)
            resized = cv2.resize(pooled, (self.screen_size, self.screen_size), interpolation=cv2.INTER_AREA)
            return np.asarray(cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY), dtype=np.uint8)

        # Nature/Dopamine-style Atari preprocessing: grayscale: max-pool, resize and shape to: [self.screen_size, self.screen_size, 1]
        pooled = np.maximum(frame1, frame2)
        resized = cv2.resize(pooled, (self.screen_size, self.screen_size), interpolation=cv2.INTER_AREA)
        resized = np.asarray(resized, dtype=np.uint8)
        return resized[..., None]

    def load_model(self, filename):
        checkpoint_dir = os.path.dirname(filename)
        iteration = 0

        if not tf.io.gfile.exists(filename):
            print(f"dopamine_agent_wrapper: load_model: file not found: {filename}")
            return False

        with tf.io.gfile.GFile(filename, "rb") as f:
            bundle = pickle.load(f)

        success = self.agent.unbundle(checkpoint_dir, iteration, bundle)

        if success:
            print(f"dopamine_agent_wrapper: load_model: Successfully restored from: {filename}")
        else:
            print(f"dopamine_agent_wrapper: load_model: Failed to restore from: {filename}")
        return success

    def save_model(self, filename):
        checkpoint_dir = os.path.dirname(filename)
        os.makedirs(checkpoint_dir, exist_ok=True)

        bundle = self.agent.bundle_and_checkpoint(checkpoint_dir, iteration_number=0)
        if bundle is None:
            print("dopamine_agent_wrapper: save_model: failed to bundle data")
            return

        with tf.io.gfile.GFile(filename, "wb") as f:
            pickle.dump(bundle, f)

        print(f"dopamine_agent_wrapper: save_model: checkpoint saved to: {filename}")


# have the benchmark harness run this agent

if __name__ == "__main__":
    import os
    import sys

    import atari_bench

    this_module = os.path.splitext(os.path.basename(__file__))[0]
    argv = [
        "atari_bench.py",
        this_module,
    ]

    has_game = any(arg == "--game" for arg in sys.argv)
    if not has_game:
        argv.extend(["--game", "ms_pacman"])

    # append extra args
    if len(sys.argv) > 1:
        argv.extend(sys.argv[1:])
    print(argv)

    atari_bench.main(argv)
