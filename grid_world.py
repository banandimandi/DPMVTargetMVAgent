from enum import Enum
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame


class Actions(Enum):
    right = 0
    up = 1
    left = 2
    down = 3


class GridWorldEnv(gym.Env):
    metadata = {"render_mode": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None, size=5, gamma=.95, seed=1997):
        self.size = size
        self.window_size = 512
        self.gamma = gamma
        self.rng = np.random.default_rng(seed=seed)
        self.probability_vector = [.8, .1, .1]
        self.observation_space = spaces.Box(0, size - 1, shape=(2,), dtype=int)

        self.action_space = spaces.Discrete(4)

        self._action_to_direction = {
            Actions.right.value: np.array([1, 0]),
            Actions.up.value: np.array([0, 1]),
            Actions.left.value: np.array([-1, 0]),
            Actions.down.value: np.array([0, -1])
        }

        assert render_mode is None or render_mode in self.metadata["render_mode"]

        self.render_mode = render_mode

        self.window = None
        self.clock = None

    def _get_obs(self):
        return {
            "agent": self._agent_location,
            "target": self._target_location
        }

    def _get_info(self):
        return {
            "distance": np.linalg.norm(
                self._agent_location - self._target_location, ord=1
            )
        }

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)
        self._agent_location = self.np_random.integers(
            0, self.size, size=2, dtype=int
        )

        self._target_location = self._agent_location

        while np.array_equal(self._agent_location, self._target_location):
            self._target_location = self.np_random.integers(
                0, self.size, size = 2, dtype = int
            )
        state = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()
        return state, info

    def step(self, action):

        main_direction = self._action_to_direction[action]
        dx, dy = main_direction

        movement_options = [
            main_direction,
            np.array([-dy, dx]),
            np.array([dy, -dx])
        ]

        action_idx = self.rng.choice(len(movement_options), p=self.probability_vector)
        chosen_direction = movement_options[action_idx]

        self._agent_location = np.clip(
            self._agent_location + chosen_direction, 0, self.size - 1
        )

        # An episode is done iff the agent has reached the target
        terminated = np.array_equal(self._agent_location, self._target_location)
        reward = 1 if terminated else -1  # Binary sparse rewards
        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()
        return observation, reward, terminated, False, info

    def is_terminal(self, state):
        agent_pos = state[0]

        target_pos = state[1]
        return np.array_equal(agent_pos, target_pos)

    def transition(self, state, action):
        """ This function takes a current state and an intended direction as input. Intended
        movement is executed with 80% probability. np.flip() (*-1) is used to get the perpendicular movement directions """
        agent_pos = np.array(state[0])

        target_pos = np.array(state[1])


        trans_dynamics = []
        intended_prob = .8
        slip_prob = .1
        directions = []


        main_direction = self._action_to_direction[action]
        slip_direction = np.flip(main_direction)
        sec_slip_direction = slip_direction * - 1

        directions.extend([
            (intended_prob, main_direction), (slip_prob, slip_direction), (slip_prob, sec_slip_direction),
        ])

        for outcome in directions:
            next_state = np.clip(
                agent_pos + outcome[1], 0, self.size - 1
            )
            next_state = (next_state, target_pos)
            reward = 1 if self.is_terminal(next_state) else -1

            trans_dynamics.append((outcome[0], tuple(next_state),
                                   reward))  ## next_state is converted to tuple, for indexing in value tables

        return trans_dynamics

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))
        pix_square_size = (
                self.window_size / self.size
        )

        """NEEDS EXPLANATION"""
        pygame.draw.rect(
            canvas,
            (255, 0, 0),
            pygame.Rect(
                pix_square_size * self._target_location,
                (pix_square_size, pix_square_size)
            )
        )
        """NEEDS EXPLANATION"""
        pygame.draw.circle(
            canvas,
            (0, 0, 255),
            (self._agent_location + 0.5) * pix_square_size,
            pix_square_size / 3
        )

        # Finally, add some gridlines
        for x in range(self.size + 1):
            pygame.draw.line(
                canvas,
                0,
                (0, pix_square_size * x),
                (self.window_size, pix_square_size * x),
                width=2,
            )
            pygame.draw.line(
                canvas,
                0,
                (pix_square_size * x, 0),
                (pix_square_size * x, self.window_size),
                width=2,
            )
        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
