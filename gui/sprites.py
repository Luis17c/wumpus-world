"""Desenho procedural dos elementos do mundo.

Em vez de depender de arquivos PNG (que podem faltar), todos os sprites são
desenhados vetorialmente com primitivas do pygame. Isso mantém o projeto
autocontido e portável, sem perder impacto visual.
"""

from __future__ import annotations

import math
from typing import Tuple

import pygame

Color = Tuple[int, int, int]

# Paleta
GOLD = (255, 205, 40)
GOLD_DARK = (200, 150, 10)
PIT_DARK = (15, 15, 25)
WUMPUS_BODY = (140, 40, 160)
WUMPUS_DARK = (90, 20, 110)
AGENT_BODY = (40, 130, 230)
AGENT_DARK = (20, 80, 160)
WHITE = (245, 245, 245)
RED = (220, 60, 60)
GREEN = (70, 200, 120)


def _center(rect: pygame.Rect) -> Tuple[int, int]:
    return rect.centerx, rect.centery


def _darken(color: Color, factor: float = 0.6) -> Color:
    return (int(color[0] * factor), int(color[1] * factor), int(color[2] * factor))


def draw_agent(surface: pygame.Surface, rect: pygame.Rect, direction: Tuple[int, int],
               has_gold: bool, body_color: Color = AGENT_BODY) -> None:
    """Desenha o agente (robô) com indicador de direção e cor configurável."""
    cx, cy = _center(rect)
    r = int(min(rect.width, rect.height) * 0.30)
    pygame.draw.circle(surface, _darken(body_color), (cx, cy), r + 3)
    pygame.draw.circle(surface, body_color, (cx, cy), r)
    # olhos
    eye = max(2, r // 5)
    pygame.draw.circle(surface, WHITE, (cx - r // 3, cy - r // 4), eye)
    pygame.draw.circle(surface, WHITE, (cx + r // 3, cy - r // 4), eye)
    pygame.draw.circle(surface, (20, 20, 20), (cx - r // 3, cy - r // 4), max(1, eye // 2))
    pygame.draw.circle(surface, (20, 20, 20), (cx + r // 3, cy - r // 4), max(1, eye // 2))
    # seta de direção
    dx, dy = direction
    tip = (cx + dx * (r + 8), cy - dy * (r + 8))
    left = (cx + dx * r - dy * 6, cy - dy * r - dx * 6)
    right = (cx + dx * r + dy * 6, cy - dy * r + dx * 6)
    pygame.draw.polygon(surface, GOLD if has_gold else WHITE, [tip, left, right])


def draw_gold(surface: pygame.Surface, rect: pygame.Rect) -> None:
    """Desenha o ouro como uma gema brilhante."""
    cx, cy = _center(rect)
    s = int(min(rect.width, rect.height) * 0.22)
    pts = [(cx, cy - s), (cx + s, cy), (cx, cy + s), (cx - s, cy)]
    pygame.draw.polygon(surface, GOLD, pts)
    pygame.draw.polygon(surface, GOLD_DARK, pts, 2)
    pygame.draw.line(surface, WHITE, (cx - s // 3, cy - s // 3), (cx, cy), 2)


def draw_pit(surface: pygame.Surface, rect: pygame.Rect) -> None:
    """Desenha um poço como um buraco escuro com gradiente radial."""
    cx, cy = _center(rect)
    r = int(min(rect.width, rect.height) * 0.32)
    for i in range(r, 0, -2):
        shade = int(20 + (r - i) * 1.2)
        pygame.draw.circle(surface, (shade // 3, shade // 3, shade // 2), (cx, cy), i)
    pygame.draw.circle(surface, PIT_DARK, (cx, cy), max(2, r // 3))


def draw_wumpus(surface: pygame.Surface, rect: pygame.Rect, alive: bool = True) -> None:
    """Desenha o Wumpus como um monstro; cinza e com 'X' nos olhos se morto."""
    cx, cy = _center(rect)
    r = int(min(rect.width, rect.height) * 0.30)
    body = WUMPUS_BODY if alive else (110, 110, 110)
    dark = WUMPUS_DARK if alive else (80, 80, 80)
    pygame.draw.circle(surface, dark, (cx, cy + 2), r + 3)
    pygame.draw.circle(surface, body, (cx, cy), r)
    # chifres
    pygame.draw.polygon(surface, dark, [(cx - r, cy - r // 2), (cx - r // 2, cy - r),
                                        (cx - r // 3, cy - r // 2)])
    pygame.draw.polygon(surface, dark, [(cx + r, cy - r // 2), (cx + r // 2, cy - r),
                                        (cx + r // 3, cy - r // 2)])
    eye = max(2, r // 4)
    if alive:
        pygame.draw.circle(surface, RED, (cx - r // 3, cy - r // 6), eye)
        pygame.draw.circle(surface, RED, (cx + r // 3, cy - r // 6), eye)
    else:
        for sx in (-1, 1):
            ex = cx + sx * (r // 3)
            ey = cy - r // 6
            pygame.draw.line(surface, (40, 40, 40), (ex - eye, ey - eye), (ex + eye, ey + eye), 2)
            pygame.draw.line(surface, (40, 40, 40), (ex - eye, ey + eye), (ex + eye, ey - eye), 2)
    # boca
    pygame.draw.arc(surface, (20, 20, 20), (cx - r // 2, cy, r, r // 2), math.pi, 2 * math.pi, 2)


def draw_breeze(surface: pygame.Surface, rect: pygame.Rect) -> None:
    """Pequeno indicador de brisa no canto superior esquerdo da célula."""
    x = rect.left + 6
    y = rect.top + 6
    for i in range(3):
        pygame.draw.arc(surface, (120, 200, 255),
                        (x, y + i * 5, 16, 10), 0.3, math.pi - 0.3, 2)


def draw_stench(surface: pygame.Surface, rect: pygame.Rect) -> None:
    """Pequeno indicador de cheiro no canto superior direito da célula."""
    x = rect.right - 22
    y = rect.top + 6
    for i in range(3):
        off = (i % 2) * 4
        pygame.draw.line(surface, (140, 220, 140),
                         (x + off, y + i * 5), (x + 12 + off, y + i * 5), 2)


def draw_glitter(surface: pygame.Surface, rect: pygame.Rect) -> None:
    """Brilho sutil indicando ouro percebido."""
    cx = rect.centerx
    y = rect.bottom - 10
    pygame.draw.circle(surface, GOLD, (cx, y), 4)
