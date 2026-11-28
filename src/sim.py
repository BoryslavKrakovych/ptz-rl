"""PTZ camera + moving target simulation (pure NumPy, no RL dependencies).

World: square [0, 1] x [0, 1]. The camera looks at a window centred at (cx, cy)
with width 1 / zoom. The target moves with smooth random velocity.
"""
import numpy as np

# Discrete actions
STAY, LEFT, RIGHT, UP, DOWN, ZOOM_IN, ZOOM_OUT = range(7)
N_ACTIONS = 7


class PTZSim:
    def __init__(self, pan_step=0.025, zoom_step=1.1, zoom_min=1.0, zoom_max=8.0,
                 speed_range=(0.005, 0.025), turn_prob=0.03, horizon=300, seed=None):
        self.pan_step, self.zoom_step = pan_step, zoom_step
        self.zoom_min, self.zoom_max = zoom_min, zoom_max
        self.speed_range, self.turn_prob, self.horizon = speed_range, turn_prob, horizon
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.target = self.rng.uniform(0.3, 0.7, 2)
        self.speed = self.rng.uniform(*self.speed_range)      # every episode: a different target speed
        self.vel = self.rng.normal(0, 1, 2)
        self.vel *= self.speed / (np.linalg.norm(self.vel) + 1e-9)
        self.cam = self.target + self.rng.normal(0, 0.05, 2)   # start roughly on target
        self.zoom = 2.0
        self.t = 0
        self.prev_rel = self.relative()
        return self.observe()

    @property
    def half_width(self):
        return 0.5 / self.zoom

    def relative(self):
        """Target position in view coordinates: (0, 0) = centre, |x| <= 1 = inside the frame."""
        return (self.target - self.cam) / self.half_width

    def visible(self):
        return bool(np.all(np.abs(self.relative()) <= 1.0))

    def observe(self):
        """What the agent sees: target offset (only if visible), visibility flag, zoom level,
        and the offset change since the previous frame (motion cue, like frame stacking).
        """
        vis = self.visible()
        rel = self.relative() if vis else np.zeros(2)
        motion = np.clip(rel - self.prev_rel, -1, 1) if vis else np.zeros(2)
        z = (np.log(self.zoom) - np.log(self.zoom_min)) / (np.log(self.zoom_max) - np.log(self.zoom_min))
        return np.array([rel[0], rel[1], float(vis), z, motion[0], motion[1]], dtype=np.float32)

    def _move_target(self):
        # smooth random walk + occasional sharp turns, bounces off the walls
        if self.rng.random() < self.turn_prob:
            self.vel = self.rng.normal(0, 1, 2)
        self.vel += self.rng.normal(0, self.speed * 0.3, 2)
        self.vel *= self.speed / (np.linalg.norm(self.vel) + 1e-9)
        self.target += self.vel
        for i in range(2):
            if not 0.0 <= self.target[i] <= 1.0:
                self.vel[i] *= -1
                self.target[i] = np.clip(self.target[i], 0.0, 1.0)

    def step(self, action: int):
        if action == LEFT:
            self.cam[0] -= self.pan_step
        elif action == RIGHT:
            self.cam[0] += self.pan_step
        elif action == UP:
            self.cam[1] += self.pan_step
        elif action == DOWN:
            self.cam[1] -= self.pan_step
        elif action == ZOOM_IN:
            self.zoom = min(self.zoom * self.zoom_step, self.zoom_max)
        elif action == ZOOM_OUT:
            self.zoom = max(self.zoom / self.zoom_step, self.zoom_min)
        self.cam = np.clip(self.cam, 0.0, 1.0)

        self.prev_rel = self.relative()   # offset after the camera move, before the target moves
        self._move_target()
        self.t += 1

        vis = self.visible()
        if vis:
            # reward: centred AND close-up (zoom) — a trade-off: high zoom makes losing the target easier
            centred = 1.0 - min(np.linalg.norm(self.relative()) / np.sqrt(2), 1.0)
            reward = centred * (self.zoom / self.zoom_max) ** 0.5
        else:
            reward = -1.0
        done = self.t >= self.horizon
        return self.observe(), float(reward), done, {"visible": vis, "zoom": self.zoom}
