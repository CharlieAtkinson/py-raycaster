import math
import os
import time
from datetime import datetime

import numpy as np
import pygame

from engine.camera import Camera
from engine.raycaster import render_frame
from engine.textures import build_sprite_bank
from engine.world import DOOR_TILE, HALF_WALL_TILE, World

RENDER_W, RENDER_H = 800, 600
MOUSE_SENSITIVITY = 0.003
LEVEL_FILES = ["maps/level_1.json", "maps/level_2.json"]


def format_time(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds % 60.0
    return f"{mins:02d}:{secs:05.2f}"


def save_screenshot(screen: pygame.Surface) -> None:
    os.makedirs("screenshots", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join("screenshots", f"milestone_{timestamp}.png")
    pygame.image.save(screen, path)
    print(f"Saved screenshot: {path}")


def shoot_hitscan(camera: Camera, world: World, center_wall_dist: float) -> bool:
    best_target = None
    best_dist = center_wall_dist

    for ent in world.entities:
        if not ent.alive:
            continue
        to_ent_x = ent.x - camera.pos[0]
        to_ent_y = ent.y - camera.pos[1]
        forward_dist = to_ent_x * camera.dir[0] + to_ent_y * camera.dir[1]

        if 0.2 < forward_dist < best_dist:
            perp_offset = abs(to_ent_x * camera.dir[1] - to_ent_y * camera.dir[0])
            if perp_offset < 0.35:
                best_dist = forward_dist
                best_target = ent

    if best_target is not None:
        best_target.hp -= 50
        best_target.hit_flash = 0.15
        if best_target.hp <= 0:
            best_target.alive = False
            return True
    return False


def draw_weapon_and_hud(
    screen: pygame.Surface,
    screen_w: int,
    view_h: int,
    hud_h: int,
    font: pygame.font.Font,
    big_font: pygame.font.Font,
    fire_timer: float,
    damage_flash: float,
    camera: Camera,
    world: World,
    level_idx: int,
    health: int,
    ammo: int,
    fps: float,
    elapsed_time: float,
    cleared: bool,
    game_over: bool,
) -> None:
    cx, cy = screen_w // 2, view_h // 2

    if damage_flash > 0.0:
        overlay = pygame.Surface((screen_w, view_h), pygame.SRCALPHA)
        alpha = int(min(140, damage_flash * 380))
        overlay.fill((220, 30, 30, alpha))
        screen.blit(overlay, (0, 0))

    # Crosshair
    pygame.draw.line(screen, (220, 255, 220), (cx - 14, cy), (cx + 14, cy), 3)
    pygame.draw.line(screen, (220, 255, 220), (cx, cy - 14), (cx, cy + 14), 3)

    # First-person pistol with recoil + walking sway
    recoil_y = int(math.sin((fire_timer / 0.18) * math.pi) * 32) if fire_timer > 0 else 0
    sway_x = int(math.cos(camera.bob_phase * 0.5) * abs(camera.bob_offset) * 1.4)
    sway_y = int(abs(camera.bob_offset) * 1.2)

    gun_x = cx - 64 + sway_x
    gun_y = view_h - 240 + recoil_y + sway_y

    if fire_timer > 0.11:
        pygame.draw.circle(screen, (255, 220, 90), (cx + sway_x, gun_y - 20), 48)
        pygame.draw.circle(screen, (255, 255, 220), (cx + sway_x, gun_y - 20), 26)

    pygame.draw.rect(screen, (55, 60, 68), (gun_x + 36, gun_y, 56, 150))
    pygame.draw.rect(screen, (85, 92, 102), (gun_x + 44, gun_y + 12, 40, 110))
    pygame.draw.rect(screen, (45, 35, 30), (gun_x + 24, gun_y + 140, 80, 110))

    if game_over:
        banner = pygame.Surface((820, 180), pygame.SRCALPHA)
        banner.fill((30, 12, 15, 230))
        pygame.draw.rect(banner, (235, 70, 70), (0, 0, 820, 180), 4)
        title_surf = big_font.render("AGENT DOWN!", True, (255, 90, 90))
        sub_surf = font.render("PRESS [R] TO RETRY SECTOR", True, (240, 245, 255))
        banner.blit(title_surf, (410 - title_surf.get_width() // 2, 34))
        banner.blit(sub_surf, (410 - sub_surf.get_width() // 2, 112))
        screen.blit(banner, (cx - 410, cy - 120))
    elif cleared:
        banner = pygame.Surface((860, 180), pygame.SRCALPHA)
        banner.fill((15, 20, 32, 230))
        pygame.draw.rect(banner, (90, 220, 130), (0, 0, 860, 180), 4)
        has_next = level_idx + 1 < len(LEVEL_FILES)
        title_text = "SECTOR CLEARED!" if has_next else "ALL SECTORS CLEARED!"
        prompt_text = (
            f"TIME: {format_time(elapsed_time)}  |  PRESS [ENTER] FOR NEXT SECTOR"
            if has_next
            else f"FINAL CAMPAIGN TIME: {format_time(elapsed_time)}  |  [R] RESTART"
        )
        title_surf = big_font.render(title_text, True, (90, 240, 140))
        sub_surf = font.render(prompt_text, True, (240, 245, 255))
        banner.blit(title_surf, (430 - title_surf.get_width() // 2, 34))
        banner.blit(sub_surf, (430 - sub_surf.get_width() // 2, 112))
        screen.blit(banner, (cx - 430, cy - 120))

    # Bottom Status Bar
    pygame.draw.rect(screen, (24, 28, 42), (0, view_h, screen_w, hud_h))
    pygame.draw.line(screen, (90, 105, 140), (0, view_h), (screen_w, view_h), 4)

    guards_left = sum(1 for e in world.entities if e.alive)
    hp_color = (90, 235, 130) if health > 40 else (245, 80, 80)
    ammo_color = (110, 205, 255) if ammo > 5 else (245, 180, 60)
    timer_color = (90, 240, 140) if cleared else (255, 220, 90)

    hp_surf = font.render(f"HP: {health}%", True, hp_color)
    ammo_surf = font.render(f"AMMO: {ammo}", True, ammo_color)
    info_surf = font.render(
        f"HOSTILES: {guards_left}   |   [E] DOOR  [LMB] FIRE  [R] RELOAD  [F3] PROFILER",
        True,
        (210, 220, 235),
    )
    time_surf = font.render(f"TIME: {format_time(elapsed_time)}", True, timer_color)

    text_y = view_h + (hud_h - hp_surf.get_height()) // 2
    screen.blit(hp_surf, (32, text_y))
    screen.blit(ammo_surf, (195, text_y))
    screen.blit(info_surf, (365, text_y))
    screen.blit(time_surf, (screen_w - time_surf.get_width() - 32, text_y))


def draw_telemetry_overlay(
    screen: pygame.Surface,
    font: pygame.font.Font,
    fps: float,
    render_ms: float,
    stats: dict[str, int],
    world_name: str,
    render_view_h: int,
) -> None:
    panel = pygame.Surface((460, 195), pygame.SRCALPHA)
    panel.fill((12, 15, 24, 215))
    pygame.draw.rect(panel, (100, 180, 255), (0, 0, 460, 195), 2)

    lines = [
        "ENGINE TELEMETRY [F3]",
        f"Sector:          {world_name}",
        f"Frame Rate:      {fps:.1f} FPS ({render_ms:.2f} ms render)",
        f"Cast Rays:       {stats['rays']} columns ({RENDER_W}x{render_view_h})",
        f"DDA Grid Steps:  {stats['dda_steps']} steps/frame",
        f"Active Sprites:  {stats['visible_sprites']} in frustum",
    ]
    for i, text in enumerate(lines):
        color = (110, 210, 255) if i == 0 else (225, 232, 245)
        surf = font.render(text, True, color)
        panel.blit(surf, (16, 14 + i * 28))

    screen.blit(panel, (20, 20))


def draw_rotating_minimap(
    screen: pygame.Surface,
    screen_w: int,
    camera: Camera,
    world: World,
    ray_hits: np.ndarray,
) -> None:
    """Renders a player-centered rotating radar in the top-right corner (forward = up)."""
    radar_size = 270
    tile_px = 20.0
    half = radar_size // 2

    radar = pygame.Surface((radar_size, radar_size), pygame.SRCALPHA)
    radar.fill((14, 17, 26, 215))

    px, py = camera.pos[0], camera.pos[1]
    dir_x, dir_y = camera.dir[0], camera.dir[1]
    # Right-hand vector perpendicular to camera.dir
    right_x, right_y = dir_y, -dir_x

    def to_radar(wx: float, wy: float) -> tuple[float, float]:
        dx = wx - px
        dy = wy - py
        forward = dx * dir_x + dy * dir_y
        right = dx * right_x + dy * right_y
        return (half + right * tile_px, half - forward * tile_px)

    # Draw rotated map tiles as polygons
    rows, cols = world.grid.shape
    for r in range(rows):
        for c in range(cols):
            tile = world.grid[r, c]
            if tile == 0:
                continue
            # Cull tiles far outside radar bounds
            if abs(r + 0.5 - px) > 10 or abs(c + 0.5 - py) > 10:
                continue

            if tile == DOOR_TILE:
                color = (80, 190, 240, 230) if world.doors[(r, c)].open_amount < 0.5 else (40, 90, 120, 110)
            elif tile == HALF_WALL_TILE:
                color = (225, 175, 50, 225)
            else:
                color = (180, 188, 202, 230)

            corners = [
                to_radar(r, c),
                to_radar(r + 1, c),
                to_radar(r + 1, c + 1),
                to_radar(r, c + 1),
            ]
            pygame.draw.polygon(radar, color, corners)

    # Draw rotated ray cone (pointing straight up)
    for hx, hy in ray_hits[::14]:
        rx, ry = to_radar(hx, hy)
        pygame.draw.line(radar, (255, 220, 80, 75), (half, half), (rx, ry), 1)

    # Draw living enemies
    for ent in world.entities:
        if not ent.alive:
            continue
        ex, ey = to_radar(ent.x, ent.y)
        if 0 <= ex <= radar_size and 0 <= ey <= radar_size:
            pygame.draw.circle(radar, (255, 75, 75), (int(ex), int(ey)), 5)

    # Player arrow fixed at center pointing straight up
    pygame.draw.polygon(
        radar,
        (255, 255, 255),
        [(half, half - 8), (half - 5, half + 6), (half, half + 3), (half + 5, half + 6)],
    )

    # Crisp radar frame & "N / FWD" marker
    pygame.draw.rect(radar, (100, 115, 145), (0, 0, radar_size, radar_size), 3)
    screen.blit(radar, (screen_w - radar_size - 20, 20))


def set_mouse_capture(captured: bool) -> None:
    pygame.mouse.set_visible(not captured)
    pygame.event.set_grab(captured)
    pygame.mouse.get_rel()


def main() -> None:
    pygame.init()

    # Fill the entire primary monitor seamlessly
    desktop_w, desktop_h = pygame.display.get_desktop_sizes()[0]
    screen = pygame.display.set_mode((desktop_w, desktop_h), pygame.NOFRAME)

    hud_h = max(90, int(desktop_h * 0.10))
    view_h = desktop_h - hud_h
    render_view_h = int(RENDER_W * (view_h / desktop_w))

    font = pygame.font.SysFont("consolas", 22, bold=True)
    big_font = pygame.font.SysFont("consolas", 46, bold=True)
    tele_font = pygame.font.SysFont("consolas", 18, bold=True)
    clock = pygame.time.Clock()

    sprite_stack = build_sprite_bank()
    level_idx = 0
    world = World(LEVEL_FILES[level_idx])
    camera = Camera(*world.player_start)

    frame_buffer = np.zeros((RENDER_W, render_view_h, 3), dtype=np.uint8)
    render_surface = pygame.Surface((RENDER_W, render_view_h))

    show_minimap = True
    show_telemetry = False
    mouse_captured = True
    fire_timer = 0.0
    damage_flash = 0.0
    health = 100
    ammo = 30
    elapsed_time = 0.0
    z_buffer = np.full(RENDER_W, 100.0)
    set_mouse_capture(mouse_captured)

    running = True
    while running:
        dt = min(clock.tick(0) / 1000.0, 0.05)
        fire_timer = max(0.0, fire_timer - dt)
        damage_flash = max(0.0, damage_flash - dt)

        guards_left = sum(1 for e in world.entities if e.alive)
        cleared = guards_left == 0
        game_over = health <= 0
        if not cleared and not game_over:
            elapsed_time += dt

        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_F12:
                    save_screenshot(screen)
                elif event.key == pygame.K_F3:
                    show_telemetry = not show_telemetry
                elif event.key == pygame.K_m:
                    show_minimap = not show_minimap
                elif event.key == pygame.K_TAB:
                    mouse_captured = not mouse_captured
                    set_mouse_capture(mouse_captured)
                elif event.key == pygame.K_e and not game_over:
                    world.interact_door(camera.pos, camera.dir)
                elif event.key == pygame.K_r:
                    if game_over:
                        level_idx = 0
                        elapsed_time = 0.0
                    world = World(LEVEL_FILES[level_idx])
                    camera = Camera(*world.player_start)
                    health = 100
                    ammo = 30
                elif event.key == pygame.K_RETURN and cleared and level_idx + 1 < len(LEVEL_FILES):
                    level_idx += 1
                    world = World(LEVEL_FILES[level_idx])
                    camera = Camera(*world.player_start)
                    health = min(100, health + 25)
                    ammo += 15
            elif (
                event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1
                and fire_timer == 0.0
                and not game_over
                and ammo > 0
            ):
                ammo -= 1
                fire_timer = 0.18
                if shoot_hitscan(camera, world, z_buffer[RENDER_W // 2]):
                    ammo += 6

        if not game_over:
            keys = pygame.key.get_pressed()
            forward = float(keys[pygame.K_w]) - float(keys[pygame.K_s])
            strafe = float(keys[pygame.K_d]) - float(keys[pygame.K_a])
            rot = float(keys[pygame.K_LEFT]) - float(keys[pygame.K_RIGHT])

            if forward != 0.0 or strafe != 0.0:
                camera.move(forward, strafe, dt, world)
            else:
                camera.damp_bob()
            if rot != 0.0:
                camera.rotate(rot * camera.rot_speed * dt)

            if mouse_captured:
                dx, _ = pygame.mouse.get_rel()
                if dx != 0:
                    camera.rotate(-dx * MOUSE_SENSITIVITY)

            dmg = world.update(dt, camera.pos)
            if dmg > 0:
                health = max(0, health - dmg)
                damage_flash = 0.35

        t0 = time.perf_counter()
        ray_hits, z_buffer, stats = render_frame(frame_buffer, camera, world, sprite_stack)
        render_ms = (time.perf_counter() - t0) * 1000.0

        pygame.surfarray.blit_array(render_surface, frame_buffer)
        pygame.transform.scale(render_surface, (desktop_w, view_h), screen.subsurface((0, 0, desktop_w, view_h)))

        draw_weapon_and_hud(
            screen, desktop_w, view_h, hud_h, font, big_font, fire_timer, damage_flash, camera,
            world, level_idx, health, ammo, clock.get_fps(), elapsed_time, cleared, game_over,
        )

        if show_minimap:
            draw_rotating_minimap(screen, desktop_w, camera, world, ray_hits)
        if show_telemetry:
            draw_telemetry_overlay(screen, tele_font, clock.get_fps(), render_ms, stats, world.name, render_view_h)

        pygame.display.set_caption(f"Py-Raycaster | {world.name}")
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()