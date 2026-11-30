import os

import numpy as np
import pygame

TEX_SIZE = 64
TRANSPARENT_KEY = (255, 0, 255)


def load_texture(filename: str, fallback_fn) -> np.ndarray:
    path = os.path.join("assets", filename)
    if os.path.exists(path):
        surf = pygame.image.load(path).convert()
        surf = pygame.transform.scale(surf, (TEX_SIZE, TEX_SIZE))
        return pygame.surfarray.array3d(surf).astype(np.uint8)
    return fallback_fn()


def _make_guard_sprite(flash: bool = False, dead: bool = False, shooting: bool = False) -> np.ndarray:
    tex = np.full((TEX_SIZE, TEX_SIZE, 3), TRANSPARENT_KEY, dtype=np.uint8)
    if dead:
        tex[12:52, 52:62] = (130, 30, 30)
        tex[16:46, 54:60] = (60, 75, 55)
        return tex

    uniform = (240, 240, 240) if flash else (55, 95, 65)
    skin = (255, 220, 220) if flash else (215, 165, 130)
    tex[22:29, 44:62] = (40, 40, 45)
    tex[35:42, 44:62] = (40, 40, 45)
    tex[20:44, 22:45] = uniform
    tex[25:39, 10:22] = skin
    tex[24:40, 8:12] = (45, 50, 55)
    tex[27:37, 14:17] = (220, 45, 45)

    # Rifle & muzzle flash when firing
    tex[29:35, 30:40] = (35, 38, 42)
    if shooting:
        tex[26:38, 28:38] = (255, 220, 70)
        tex[29:35, 30:36] = (255, 255, 230)
    return tex


def build_sprite_bank() -> np.ndarray:
    """Returns stacked (4, 64, 64, 3) array: guard, guard_hit, guard_dead, guard_shoot."""
    sprites = [
        load_texture("sprite_guard.png", lambda: _make_guard_sprite(False, False, False)),
        _make_guard_sprite(True, False, False),
        _make_guard_sprite(False, True, False),
        _make_guard_sprite(False, False, True),
    ]
    return np.stack(sprites, axis=0)