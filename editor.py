import json
import os

import pygame

GRID_ROWS, GRID_COLS = 18, 20
TILE_SIZE = 44
SIDEBAR_W = 280
WIN_W = GRID_COLS * TILE_SIZE + SIDEBAR_W
WIN_H = GRID_ROWS * TILE_SIZE

PALETTE = {
    0: ("Floor (Walkable)", (42, 44, 52)),
    1: ("Brick Wall (Red)", (175, 55, 50)),
    2: ("Slate Wall (Blue)", (65, 95, 145)),
    3: ("Tech Wall (Teal)", (55, 135, 115)),
    4: ("Low Cover (Amber)", (200, 155, 45)),
    9: ("Sliding Door", (110, 185, 225)),
}


def load_level(path: str) -> tuple[list[list[int]], list[float], list[dict]]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data["grid"], data["player_start"], data.get("entities", [])
    grid = [[1 if r in (0, GRID_ROWS - 1) or c in (0, GRID_COLS - 1) else 0 for c in range(GRID_COLS)] for r in range(GRID_ROWS)]
    return grid, [2.5, 2.5], []


def save_level(path: str, name: str, grid: list[list[int]], player_start: list[float], entities: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "name": name,
        "player_start": player_start,
        "grid": grid,
        "entities": entities,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Exported level to {path}")


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Py-Raycaster | 2D Level Editor")
    font = pygame.font.SysFont("consolas", 16, bold=True)
    clock = pygame.time.Clock()

    target_path = "maps/level_1.json"
    grid, player_start, entities = load_level(target_path)
    selected_brush = 1  # Tile IDs (0,1,2,3,4,9) or "player" or "guard"
    status_msg = "Loaded maps/level_1.json"

    running = True
    while running:
        clock.tick(60)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_0:
                    selected_brush = 0
                elif event.key == pygame.K_1:
                    selected_brush = 1
                elif event.key == pygame.K_2:
                    selected_brush = 2
                elif event.key == pygame.K_3:
                    selected_brush = 3
                elif event.key == pygame.K_4:
                    selected_brush = 4
                elif event.key == pygame.K_9:
                    selected_brush = 9
                elif event.key == pygame.K_p:
                    selected_brush = "player"
                elif event.key == pygame.K_g:
                    selected_brush = "guard"
                elif event.key == pygame.K_s and (pygame.key.get_mods() & pygame.KMOD_CTRL):
                    save_level(target_path, "Custom Sector", grid, player_start, entities)
                    status_msg = f"Saved {target_path}!"

        # Paint tiles or place spawns with Left Click; erase with Right Click
        mouse_buttons = pygame.mouse.get_pressed()
        if mouse_buttons[0] or mouse_buttons[2]:
            mx, my = pygame.mouse.get_pos()
            c, r = mx // TILE_SIZE, my // TILE_SIZE
            if 0 <= r < len(grid) and 0 <= c < len(grid[0]):
                if mouse_buttons[2]:
                    grid[r][c] = 0
                    entities = [e for e in entities if not (int(e["x"]) == r and int(e["y"]) == c)]
                elif isinstance(selected_brush, int):
                    grid[r][c] = selected_brush
                elif selected_brush == "player" and grid[r][c] == 0:
                    player_start = [r + 0.5, c + 0.5]
                elif selected_brush == "guard" and grid[r][c] == 0:
                    if not any(int(e["x"]) == r and int(e["y"]) == c for e in entities):
                        entities.append({"type": "guard", "x": r + 0.5, "y": c + 0.5})

        screen.fill((22, 24, 32))

        # Draw grid
        for r in range(len(grid)):
            for c in range(len(grid[0])):
                tile = grid[r][c]
                color = PALETTE.get(tile, ("Wall", (150, 150, 150)))[1]
                pygame.draw.rect(screen, color, (c * TILE_SIZE, r * TILE_SIZE, TILE_SIZE - 1, TILE_SIZE - 1))

        # Draw entities & player start
        for ent in entities:
            cx, cy = int(ent["y"] * TILE_SIZE), int(ent["x"] * TILE_SIZE)
            pygame.draw.circle(screen, (245, 75, 75), (cx, cy), 10)

        px, py = int(player_start[1] * TILE_SIZE), int(player_start[0] * TILE_SIZE)
        pygame.draw.circle(screen, (90, 240, 140), (px, py), 11)

        # Sidebar UI
        sx = len(grid[0]) * TILE_SIZE + 18
        instructions = [
            "LEVEL EDITOR CONTROLS",
            "---------------------",
            "[0] Erase / Floor",
            "[1] Brick Wall",
            "[2] Slate Wall",
            "[3] Tech Wall",
            "[4] Low Cover",
            "[9] Sliding Door",
            "[P] Player Start",
            "[G] Enemy Guard",
            "",
            "[LMB] Place Brush",
            "[RMB] Clear Cell",
            "[Ctrl+S] Save JSON",
            "",
            f"Brush: {selected_brush}",
            status_msg,
        ]
        for idx, line in enumerate(instructions):
            col = (110, 210, 255) if idx == 0 else ((90, 240, 140) if idx >= 15 else (215, 222, 235))
            screen.blit(font.render(line, True, col), (sx, 20 + idx * 28))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()