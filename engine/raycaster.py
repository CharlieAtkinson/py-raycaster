from numba import njit
import numpy as np
from engine.camera import Camera
from engine.textures import TEX_SIZE
from engine.world import DOOR_TILE, HALF_WALL_TILE, World

SPRITE_KEY_TO_IDX = {"guard": 0, "guard_hit": 1, "guard_dead": 2, "guard_shoot": 3}

WALL_PALETTE = np.array([
    [195, 62, 56],    # 0 -> Tile 1 (Brick Red)
    [72, 108, 168],   # 1 -> Tile 2 (Slate Blue)
    [60, 155, 132],   # 2 -> Tile 3 (Tech Teal)
    [225, 175, 50],   # 3 -> Tile 4 (Low cover)
    [125, 142, 160],  # 4 -> Tile 9 (Sliding door)
], dtype=np.float32)


@njit(fastmath=True)
def _cast_walls_jit(
    buffer: np.ndarray,
    z_buffer: np.ndarray,
    hw_z_buffer: np.ndarray,
    ray_hits: np.ndarray,
    pos_x: float,
    pos_y: float,
    dir_x: float,
    dir_y: float,
    plane_x: float,
    plane_y: float,
    bob_px: int,
    grid: np.ndarray,
    door_open_grid: np.ndarray,
    wall_palette: np.ndarray,
) -> int:
    width, height, _ = buffer.shape
    half_h = height // 2 + bob_px
    total_dda_steps = 0

    hw_dist = np.zeros(4, dtype=np.float64)
    hw_side = np.zeros(4, dtype=np.int32)
    hit_tiles = np.zeros(width, dtype=np.int32)
    hit_sides = np.zeros(width, dtype=np.int32)

    for x in range(width):
        camera_x = 2.0 * x / width - 1.0
        ray_dir_x = dir_x + plane_x * camera_x
        ray_dir_y = dir_y + plane_y * camera_x

        map_x = int(pos_x)
        map_y = int(pos_y)

        delta_dist_x = abs(1.0 / ray_dir_x) if ray_dir_x != 0.0 else 1e30
        delta_dist_y = abs(1.0 / ray_dir_y) if ray_dir_y != 0.0 else 1e30

        if ray_dir_x < 0.0:
            step_x = -1
            side_dist_x = (pos_x - map_x) * delta_dist_x
        else:
            step_x = 1
            side_dist_x = (map_x + 1.0 - pos_x) * delta_dist_x

        if ray_dir_y < 0.0:
            step_y = -1
            side_dist_y = (pos_y - map_y) * delta_dist_y
        else:
            step_y = 1
            side_dist_y = (map_y + 1.0 - pos_y) * delta_dist_y

        hit = 0
        side = 0
        perp_dist = 0.0
        hw_count = 0

        while hit == 0:
            total_dda_steps += 1
            if side_dist_x < side_dist_y:
                side_dist_x += delta_dist_x
                map_x += step_x
                side = 0
            else:
                side_dist_y += delta_dist_y
                map_y += step_y
                side = 1

            tile = grid[map_x, map_y]
            if tile == HALF_WALL_TILE:
                if hw_count < 4:
                    d = (side_dist_x - delta_dist_x) if side == 0 else (side_dist_y - delta_dist_y)
                    hw_dist[hw_count] = max(d, 1e-5)
                    hw_side[hw_count] = side
                    hw_count += 1
            elif tile == DOOR_TILE:
                open_amt = door_open_grid[map_x, map_y]
                if side == 0:
                    dist_to_door = side_dist_x - delta_dist_x * 0.5
                    hit_pos = pos_y + dist_to_door * ray_dir_y
                    if int(hit_pos) == map_y:
                        frac = hit_pos - np.floor(hit_pos)
                        if frac >= open_amt:
                            hit = DOOR_TILE
                            perp_dist = dist_to_door
                else:
                    dist_to_door = side_dist_y - delta_dist_y * 0.5
                    hit_pos = pos_x + dist_to_door * ray_dir_x
                    if int(hit_pos) == map_x:
                        frac = hit_pos - np.floor(hit_pos)
                        if frac >= open_amt:
                            hit = DOOR_TILE
                            perp_dist = dist_to_door
            elif tile > 0:
                hit = tile
                perp_dist = (side_dist_x - delta_dist_x) if side == 0 else (side_dist_y - delta_dist_y)

        if perp_dist < 1e-5:
            perp_dist = 1e-5

        z_buffer[x] = perp_dist
        hit_tiles[x] = hit
        hit_sides[x] = side
        hw_z_buffer[x] = hw_dist[0] if hw_count > 0 else 1e30

        ray_hits[x, 0] = pos_x + perp_dist * ray_dir_x
        ray_hits[x, 1] = pos_y + perp_dist * ray_dir_y

        pal_idx = 4 if hit == DOOR_TILE else min(max(hit - 1, 0), 2)
        line_height = int(height / perp_dist)
        draw_start = max(0, -line_height // 2 + half_h)
        draw_end = min(height, line_height // 2 + half_h)

        is_edge = False
        if x > 0:
            if (
                abs(perp_dist - z_buffer[x - 1]) > 0.35
                or hit != hit_tiles[x - 1]
                or side != hit_sides[x - 1]
            ):
                is_edge = True

        # Full brightness with subtle directional contrast on Y-facing walls
        shade = 0.84 if side == 1 else 1.0

        if is_edge:
            r, g, b = np.uint8(22), np.uint8(25), np.uint8(32)
        else:
            r = np.uint8(min(255.0, wall_palette[pal_idx, 0] * shade))
            g = np.uint8(min(255.0, wall_palette[pal_idx, 1] * shade))
            b = np.uint8(min(255.0, wall_palette[pal_idx, 2] * shade))

        for y in range(draw_start, draw_end):
            if y - draw_start < 2 or draw_end - y <= 2:
                buffer[x, y, 0] = 22
                buffer[x, y, 1] = 25
                buffer[x, y, 2] = 32
            else:
                buffer[x, y, 0] = r
                buffer[x, y, 1] = g
                buffer[x, y, 2] = b

        # Half-walls at full brightness
        for i in range(hw_count - 1, -1, -1):
            d = hw_dist[i]
            s = hw_side[i]

            full_h = int(height / d)
            y0 = max(0, half_h)
            y1 = min(height, full_h // 2 + half_h)

            s_shade = 0.84 if s == 1 else 1.0
            hr = np.uint8(min(255.0, wall_palette[3, 0] * s_shade))
            hg = np.uint8(min(255.0, wall_palette[3, 1] * s_shade))
            hb = np.uint8(min(255.0, wall_palette[3, 2] * s_shade))

            for y in range(y0, y1):
                if y - y0 < 2 or y1 - y <= 2:
                    buffer[x, y, 0] = 22
                    buffer[x, y, 1] = 25
                    buffer[x, y, 2] = 32
                else:
                    buffer[x, y, 0] = hr
                    buffer[x, y, 1] = hg
                    buffer[x, y, 2] = hb

    return total_dda_steps


@njit(fastmath=True)
def _cast_sprites_jit(
    buffer: np.ndarray,
    z_buffer: np.ndarray,
    hw_z_buffer: np.ndarray,
    pos_x: float,
    pos_y: float,
    dir_x: float,
    dir_y: float,
    plane_x: float,
    plane_y: float,
    bob_px: int,
    ent_data: np.ndarray,
    sprite_stack: np.ndarray,
) -> int:
    width, height, _ = buffer.shape
    half_h = height // 2 + bob_px
    inv_det = 1.0 / (plane_x * dir_y - dir_x * plane_y)
    visible_sprites = 0

    for i in range(ent_data.shape[0]):
        rel_x = ent_data[i, 0] - pos_x
        rel_y = ent_data[i, 1] - pos_y
        tex_idx = int(ent_data[i, 2])

        transform_x = inv_det * (dir_y * rel_x - dir_x * rel_y)
        transform_y = inv_det * (-plane_y * rel_x + plane_x * rel_y)

        if transform_y <= 0.1:
            continue

        visible_sprites += 1
        sprite_screen_x = int((width / 2.0) * (1.0 + transform_x / transform_y))
        sprite_size = abs(int(height / transform_y))
        if sprite_size <= 0:
            continue

        raw_start_y = -sprite_size // 2 + half_h
        draw_start_y = max(0, raw_start_y)
        draw_end_y = min(height, sprite_size // 2 + half_h)
        draw_start_x = max(0, -sprite_size // 2 + sprite_screen_x)
        draw_end_x = min(width, sprite_size // 2 + sprite_screen_x)

        for stripe_x in range(draw_start_x, draw_end_x):
            if transform_y >= z_buffer[stripe_x]:
                continue

            col_end_y = draw_end_y
            if transform_y > hw_z_buffer[stripe_x]:
                col_end_y = max(draw_start_y, half_h)

            tex_x = int((stripe_x - (-sprite_size // 2 + sprite_screen_x)) * TEX_SIZE / sprite_size)
            if tex_x < 0 or tex_x >= TEX_SIZE:
                continue

            for y in range(draw_start_y, col_end_y):
                tex_y = ((y - raw_start_y) * TEX_SIZE) // sprite_size
                if tex_y < 0:
                    tex_y = 0
                elif tex_y >= TEX_SIZE:
                    tex_y = TEX_SIZE - 1

                r = sprite_stack[tex_idx, tex_x, tex_y, 0]
                g = sprite_stack[tex_idx, tex_x, tex_y, 1]
                b = sprite_stack[tex_idx, tex_x, tex_y, 2]

                if r == 255 and g == 0 and b == 255:
                    continue

                # Full brightness sprites
                buffer[stripe_x, y, 0] = r
                buffer[stripe_x, y, 1] = g
                buffer[stripe_x, y, 2] = b

    return visible_sprites


def render_frame(
    buffer: np.ndarray,
    camera: Camera,
    world: World,
    sprite_stack: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    width, height, _ = buffer.shape
    bob_px = int(camera.bob_offset)
    horizon = max(1, min(height - 1, height // 2 + bob_px))

    # Bright ceiling and floor
    buffer[:, :horizon] = (64, 72, 92)
    buffer[:, horizon:] = (96, 92, 86)

    z_buffer = np.zeros(width, dtype=np.float64)
    hw_z_buffer = np.full(width, 1e30, dtype=np.float64)
    ray_hits = np.zeros((width, 2), dtype=np.float64)

    door_open_grid = np.zeros(world.grid.shape, dtype=np.float64)
    for (dx, dy), door in world.doors.items():
        door_open_grid[dx, dy] = door.open_amount

    pos_x, pos_y = float(camera.pos[0]), float(camera.pos[1])
    dir_x, dir_y = float(camera.dir[0]), float(camera.dir[1])
    plane_x, plane_y = float(camera.plane[0]), float(camera.plane[1])

    dda_steps = _cast_walls_jit(
        buffer, z_buffer, hw_z_buffer, ray_hits, pos_x, pos_y, dir_x, dir_y, plane_x, plane_y,
        bob_px, world.grid, door_open_grid, WALL_PALETTE,
    )

    sorted_entities = sorted(
        world.entities,
        key=lambda e: (pos_x - e.x) ** 2 + (pos_y - e.y) ** 2,
        reverse=True,
    )
    ent_data = np.array(
        [[e.x, e.y, SPRITE_KEY_TO_IDX[e.texture_key]] for e in sorted_entities],
        dtype=np.float64,
    )

    visible_sprites = 0
    if ent_data.shape[0] > 0:
        visible_sprites = _cast_sprites_jit(
            buffer, z_buffer, hw_z_buffer, pos_x, pos_y, dir_x, dir_y, plane_x, plane_y,
            bob_px, ent_data, sprite_stack,
        )

    stats = {
        "rays": width,
        "dda_steps": dda_steps,
        "visible_sprites": visible_sprites,
    }
    return ray_hits, z_buffer, stats