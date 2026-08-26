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

import numpy as np

from atari_bench import BenchmarkAgent


class Agent(BenchmarkAgent):

    def __init__(self, directory, seed, num_actions, total_frames, **kwargs):
        self.rng = np.random.default_rng(seed)
        self.num_actions = num_actions
        print("num_actions:", self.num_actions)
        self.chosen = None
        self.step = 0

    # --------------------------------
    # Returns the selected action index
    # --------------------------------
    def frame(self, observation_rgb8, reward, end_of_episode, eval_mode=False, **kwargs):
        if 0 == self.step % 4:
            self.chosen = int(self.rng.integers(self.num_actions))
        self.step += 1
        return self.chosen

    def save_model(self, filename):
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
