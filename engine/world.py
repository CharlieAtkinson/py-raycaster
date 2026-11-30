import json
import math
from dataclasses import dataclass

import numpy as np

HALF_WALL_TILE = 4
DOOR_TILE = 9


@dataclass
class Door:
    x: int
    y: int
    open_amount: float = 0.0
    opening: bool = False
    hold_timer: float = 0.0


@dataclass
class Entity:
    x: float
    y: float
    kind: str
    hp: int = 100
    alive: bool = True
    hit_flash: float = 0.0
    attack_cooldown: float = 1.6
    shoot_flash: float = 0.0
    speed: float = 1.7

    @property
    def texture_key(self) -> str:
        if not self.alive:
            return "guard_dead"
        if self.hit_flash > 0:
            return "guard_hit"
        if self.shoot_flash > 0:
            return "guard_shoot"
        return "guard"


class World:
    def __init__(self, map_path: str):
        with open(map_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.name: str = data.get("name", "Level")
        self.player_start: tuple[float, float] = tuple(data["player_start"])
        self.grid = np.array(data["grid"], dtype=np.int32)
        self.doors: dict[tuple[int, int], Door] = {}
        self.ammo_drops: list[tuple[float, float]] = []

        rows, cols = self.grid.shape
        for r in range(rows):
            for c in range(cols):
                if self.grid[r, c] == DOOR_TILE:
                    self.doors[(r, c)] = Door(x=r, y=c)

        self.entities: list[Entity] = [
            Entity(
                x=e["x"],
                y=e["y"],
                kind=e["type"],
                hp=100,
                attack_cooldown=1.2 + (idx % 3) * 0.4,
            )
            for idx, e in enumerate(data.get("entities", []))
            if e["type"] == "guard"
        ]

        if not self.is_walkable(*self.player_start):
            raise ValueError(f"Player start {self.player_start} is inside a wall!")
        for ent in self.entities:
            if not self.is_walkable(ent.x, ent.y):
                raise ValueError(f"Entity '{ent.kind}' at ({ent.x}, {ent.y}) is inside a wall!")

    def is_walkable(self, x: float, y: float) -> bool:
        ix, iy = int(x), int(y)
        if ix < 0 or iy < 0 or ix >= self.grid.shape[0] or iy >= self.grid.shape[1]:
            return False
        tile = self.grid[ix, iy]
        if tile == 0:
            return True
        if tile == DOOR_TILE:
            return self.doors[(ix, iy)].open_amount > 0.75
        return False

    def has_line_of_sight(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """Steps along segment from enemy to player; full walls, closed doors, and half-wall cover block sight."""
        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)
        steps = int(dist * 6) + 1
        for i in range(1, steps):
            t = i / steps
            ix = int(x0 + dx * t)
            iy = int(y0 + dy * t)
            tile = self.grid[ix, iy]
            if tile == DOOR_TILE:
                if self.doors[(ix, iy)].open_amount < 0.75:
                    return False
            elif tile > 0:  # Full walls (1, 2, 3) and low cover (4) block enemy fire
                return False
        return True

    def interact_door(self, player_pos: np.ndarray, player_dir: np.ndarray) -> None:
        for dist in (0.9, 1.5):
            tx = int(player_pos[0] + player_dir[0] * dist)
            ty = int(player_pos[1] + player_dir[1] * dist)
            if (tx, ty) in self.doors:
                door = self.doors[(tx, ty)]
                door.opening = not door.opening
                door.hold_timer = 4.0 if door.opening else 0.0
                return

    def update(self, dt: float, player_pos: np.ndarray) -> int:
        """Updates doors, enemy AI/attacks, and returns total damage dealt to player this frame."""
        damage_to_player = 0

        for door in self.doors.values():
            if door.opening:
                door.open_amount = min(1.0, door.open_amount + dt * 1.8)
                if door.open_amount >= 1.0:
                    door.hold_timer -= dt
                    if door.hold_timer <= 0:
                        if int(player_pos[0]) != door.x or int(player_pos[1]) != door.y:
                            door.opening = False
            else:
                door.open_amount = max(0.0, door.open_amount - dt * 1.8)

        for ent in self.entities:
            if ent.hit_flash > 0:
                ent.hit_flash = max(0.0, ent.hit_flash - dt)
            if ent.shoot_flash > 0:
                ent.shoot_flash = max(0.0, ent.shoot_flash - dt)

            if not ent.alive:
                continue

            dx = player_pos[0] - ent.x
            dy = player_pos[1] - ent.y
            dist = math.hypot(dx, dy)

            if dist < 9.5 and self.has_line_of_sight(ent.x, ent.y, player_pos[0], player_pos[1]):
                # Advance until within medium firing range
                if dist > 2.2:
                    step_x = (dx / dist) * ent.speed * dt
                    step_y = (dy / dist) * ent.speed * dt
                    if self.is_walkable(ent.x + step_x, ent.y):
                        ent.x += step_x
                    if self.is_walkable(ent.x, ent.y + step_y):
                        ent.y += step_y

                # Fire at player when attack cooldown expires
                ent.attack_cooldown -= dt
                if ent.attack_cooldown <= 0.0:
                    ent.attack_cooldown = 1.65
                    ent.shoot_flash = 0.22
                    damage_to_player += 12

        return damage_to_player