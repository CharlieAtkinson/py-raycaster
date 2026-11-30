import math

import numpy as np

from engine.world import World


class Camera:
    def __init__(self, x: float, y: float, dir_x: float = -1.0, dir_y: float = 0.0, fov: float = 0.90):
        self.pos = np.array([x, y], dtype=np.float64)
        self.dir = np.array([dir_x, dir_y], dtype=np.float64)
        self.plane = np.array([0.0, fov], dtype=np.float64)
        self.move_speed = 4.6
        self.rot_speed = 2.6
        self.bob_phase = 0.0
        self.bob_offset = 0.0

    def move(self, forward: float, strafe: float, dt: float, world: World) -> None:
        step = (self.dir * forward + self.plane * strafe) * self.move_speed * dt
        margin = 0.2
        sign_x = margin if step[0] > 0 else -margin
        sign_y = margin if step[1] > 0 else -margin

        moved = False
        if world.is_walkable(self.pos[0] + step[0] + sign_x, self.pos[1]):
            self.pos[0] += step[0]
            moved = True
        if world.is_walkable(self.pos[0], self.pos[1] + step[1] + sign_y):
            self.pos[1] += step[1]
            moved = True

        if moved:
            self.bob_phase += dt * 11.0
            self.bob_offset = math.sin(self.bob_phase) * 7.0
        else:
            self.bob_offset *= 0.85

    def damp_bob(self) -> None:
        self.bob_offset *= 0.85

    def rotate(self, angle: float) -> None:
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        old_dir_x = self.dir[0]
        self.dir[0] = old_dir_x * cos_a - self.dir[1] * sin_a
        self.dir[1] = old_dir_x * sin_a + self.dir[1] * cos_a

        old_plane_x = self.plane[0]
        self.plane[0] = old_plane_x * cos_a - self.plane[1] * sin_a
        self.plane[1] = old_plane_x * sin_a + self.plane[1] * cos_a