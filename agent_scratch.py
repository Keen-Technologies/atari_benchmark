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

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from atari_bench import BenchmarkAgent

# agent_scratch.py
#
# A small experimental value-based agent built directly against the benchmark
# interface. It uses a convolutional Q-network, multi-step returns, and a
# slowly updated target model. Prior experiments found the target model and a
# small number of online samples useful for this implementation.
#
# This is intentionally a minimal research example. In particular, it does
# not incorporate episode-boundary semantics into replay or bootstrapping.


class Pooled(nn.Module):
    def __init__(self, input_size, base_channels, output_channels):
        super().__init__()
        self.cnns = nn.ModuleList()
        in_channels = 1
        out_channels = base_channels
        while input_size > 2:
            c = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
            self.cnns.append(c)
            input_size //= 2
            in_channels = out_channels
            out_channels *= 2
        c = nn.Conv2d(in_channels, output_channels, kernel_size=2, bias=False)
        self.cnns.append(c)

    def forward(self, x):
        x = x.unsqueeze(dim=1)  # single channel grey scale images
        for c in self.cnns:
            x = c(x)
            if c != self.cnns[-1]:
                x = F.max_pool2d(x, kernel_size=3, padding=1, stride=2)
                x = F.relu(x)
        return x.flatten(start_dim=1)


class Agent(BenchmarkAgent):
    def __init__(self, data_dir, seed, num_actions, total_frames, **kwargs):
        self.obs_size = 128
        self.base_channels = 64
        self.policy_skip = 4
        self.train_skip = 4
        self.observation_ema_log2 = -3
        self.lr_log2 = -15
        self.explore_log2 = -6
        self.target_model_log2 = -6  # a fraction of the training network is blended into the target each training step
        self.train_batch = 32
        self.multisteps = 16
        self.discount = 0.99  # per 60 hz frame, so this is a greater discount than the standard 0.99 at 15 hz
        self.online_samples = 4

        # override parameters
        for key, value in kwargs.items():
            assert getattr(self, key) is not None
            setattr(self, key, value)

        torch.manual_seed(seed)
        torch.set_default_device("cuda")

        self.num_actions = num_actions

        self.reward_buffer = torch.zeros(total_frames)
        self.observation_buffer = torch.zeros(total_frames, self.obs_size, self.obs_size, dtype=torch.uint8)
        self.action_buffer = torch.zeros(total_frames, num_actions)

        self.model = Pooled(self.obs_size, self.base_channels, self.num_actions)
        self.target_model = copy.deepcopy(self.model)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=2**self.lr_log2)

        self.f = 0
        self.reward_seen = False
        self.trained = False
        self.selected_action_index = 0

    # This agent intentionally ignores end_of_episode and does not reset observation history
    # or alter bootstrap targets at episode boundaries.
    def frame(self, observation_rgb8, reward, end_of_episode, eval_mode=False, **kwargs):
        assert not eval_mode, "agent_scratch does not support evaluation"

        self.reward_buffer[self.f] = reward
        if reward:
            self.reward_seen = True

        # greyscale and resample the observation into observation_buffer
        grey = torch.from_numpy(observation_rgb8).cuda().float().mean(dim=2).unsqueeze(dim=0).unsqueeze(dim=0)
        resampled = F.interpolate(grey, (self.obs_size, self.obs_size), mode='area')[0, 0]
        self.observation_buffer[self.f] = torch.lerp(
            self.observation_buffer[self.f - 1].float(), resampled, 2**self.observation_ema_log2
        ).to(dtype=torch.uint8)

        # possibly select a new action
        if self.f % self.policy_skip == 0:
            if not self.trained or torch.rand(1) < 2**self.explore_log2:
                # random action
                self.selected_action_index = torch.randint(self.num_actions, (1,))[0].item()
            else:
                with torch.no_grad():
                    # evaluate Q values on the current frame using the smoothed target model
                    policy_observations = self.observation_buffer[self.f : self.f + 1].float()  # / 255.0
                    outputs = self.target_model(policy_observations)
                    # pick the highest value
                    self.selected_action_index = outputs.max(dim=1)[1][0].item()

        # mark the action in the action buffer
        self.action_buffer[self.f, self.selected_action_index] = 1.0

        # train
        if self.reward_seen and self.f % self.train_skip == 0 and self.f >= self.multisteps:
            self.trained = True
            # get the state value at the bootstrap point
            bootstrap_indexes = torch.randint(self.multisteps, self.f + 1, (self.train_batch,))
            bootstrap_indexes[: self.online_samples] = self.f - torch.arange(self.online_samples)
            bootstrap_observations = self.observation_buffer[bootstrap_indexes].float()  # / 255.0
            with torch.no_grad():
                target_values = self.target_model(bootstrap_observations)
            target_state_values, _ = target_values.max(dim=1)

            # get the rewards
            # The reward at f is a result of the action from f-1, so it should not contribute to the value of f
            train_indexes = bootstrap_indexes - self.multisteps
            reward_indexes = train_indexes.unsqueeze(dim=1) + torch.arange(1, self.multisteps + 1).unsqueeze(dim=0)
            rewards = self.reward_buffer[reward_indexes.flatten()].view(self.train_batch, self.multisteps)
            discount = self.discount ** torch.arange(self.multisteps)
            discounted_rewards = (rewards * discount.unsqueeze(dim=0)).sum(dim=1)
            target_values = discounted_rewards + target_state_values * self.discount**self.multisteps

            train_observations = self.observation_buffer[train_indexes].float()  # / 255.0
            train_values = self.model(train_observations)

            taken_actions = self.action_buffer[train_indexes]
            train_values = (train_values * taken_actions).sum(dim=1)
            loss = F.mse_loss(train_values, target_values)

            assert not torch.isnan(loss).any(), "NaN loss"

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # blend a fraction into the target model
            train_list = list(self.model.parameters())
            target_list = list(self.target_model.parameters())
            with torch.no_grad():
                for i in range(len(train_list)):
                    torch.lerp(target_list[i], train_list[i], 2**self.target_model_log2, out=target_list[i])

        self.f += 1
        return self.selected_action_index

    def save_model(self, filename: str) -> None:
        pass


# have the benchmark harness run this agent
if __name__ == '__main__':
    import os
    import sys

    import atari_bench

    this_module = os.path.splitext(os.path.basename(__file__))[0]
    argv = [
        'atari_bench.py',
        this_module,
        '--reduce_action_set',
        '2',
    ]

    has_game = any(arg == '--game' for arg in sys.argv)
    if not has_game:
        argv.extend(['--game', 'ms_pacman'])

    # append extra args
    if len(sys.argv) > 1:
        argv.extend(sys.argv[1:])
    print(argv)

    atari_bench.main(argv)
