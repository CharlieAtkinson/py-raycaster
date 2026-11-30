import json
import math

import numpy as np
import pytest

from engine.camera import Camera
from engine.raycaster import render_frame
from engine.textures import build_sprite_bank
from engine.world import World


def _write_temp_map(tmp_path, grid, player_start=(1.5, 1.5), entities=None):
    map_file = tmp_path / "test_map.json"
    payload = {
        "name": "Test Sector",
        "player_start": list(player_start),
        "grid": grid,
        "entities": entities or [],
    }
    map_file.write_text(json.dumps(payload), encoding="utf-8")
    return str(map_file)


def test_camera_rotation_preserves_orthogonality_and_magnitude():
    cam = Camera(2.5, 2.5, dir_x=-1.0, dir_y=0.0, fov=0.90)
    for _ in range(12):
        cam.rotate(0.37)

    # Direction vector remains unit length; camera plane stays perpendicular to direction
    assert math.isclose(np.linalg.norm(cam.dir), 1.0, rel_tol=1e-6)
    assert math.isclose(np.linalg.norm(cam.plane), 0.90, rel_tol=1e-6)
    assert math.isclose(np.dot(cam.dir, cam.plane), 0.0, abs_tol=1e-6)


def test_sliding_door_walkability_and_interaction(tmp_path):
    grid = [
        [1, 1, 1, 1],
        [1, 0, 9, 1],
        [1, 1, 1, 1],
    ]
    path = _write_temp_map(tmp_path, grid, player_start=(1.5, 1.1))
    world = World(path)

    # Closed door blocks movement
    assert not world.is_walkable(1.5, 2.5)

    # Facing east (+y) and interacting opens the door after updating animation timers
    world.interact_door(np.array([1.5, 1.1]), np.array([0.0, 1.0]))
    for _ in range(10):
        world.update(0.1, np.array([1.5, 1.1]))

    assert world.doors[(1, 2)].open_amount > 0.75
    assert world.is_walkable(1.5, 2.5)


def test_line_of_sight_blocked_by_walls_and_low_cover(tmp_path):
    grid = [
        [1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 4, 0, 1],
        [1, 1, 1, 1, 1],
    ]
    path = _write_temp_map(tmp_path, grid, player_start=(1.5, 1.5))
    world = World(path)

    # Clear corridor along row 1
    assert world.has_line_of_sight(1.5, 1.5, 1.5, 3.5)
    # Blocked by waist-high barricade (tile 4) at (2, 2)
    assert not world.has_line_of_sight(2.5, 1.5, 2.5, 3.5)


def test_invalid_wall_spawn_raises_value_error(tmp_path):
    grid = [
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
    ]
    path = _write_temp_map(tmp_path, grid, player_start=(1.5, 1.5))
    with pytest.raises(ValueError, match="inside a wall"):
        World(path)


def test_jit_render_frame_executes_and_populates_z_buffer(tmp_path):
    grid = [
        [1, 1, 1, 1],
        [1, 0, 0, 1],
        [1, 0, 0, 1],
        [1, 1, 1, 1],
    ]
    path = _write_temp_map(
        tmp_path,
        grid,
        player_start=(1.5, 1.5),
        entities=[{"type": "guard", "x": 2.5, "y": 2.5}],
    )
    world = World(path)
    cam = Camera(*world.player_start, dir_x=0.707, dir_y=0.707)
    buffer = np.zeros((160, 120, 3), dtype=np.uint8)
    sprites = build_sprite_bank()

    ray_hits, z_buffer, stats = render_frame(buffer, cam, world, sprites)

    assert ray_hits.shape == (160, 2)
    assert np.all(z_buffer > 0.0)
    assert stats["rays"] == 160
    assert stats["dda_steps"] > 0