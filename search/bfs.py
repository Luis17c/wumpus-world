"""Busca em largura (BFS) auxiliar.

Usada para consultas de alcançabilidade e para encontrar o caminho seguro com
menor número de passos quando todos os custos são uniformes. Serve também como
ponto de comparação didático com o A* (BFS = A* com heurística nula).
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Dict, List, Optional, Tuple

Coord = Tuple[int, int]


def neighbors4(pos: Coord, size: int) -> List[Coord]:
    x, y = pos
    cand = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
    return [(nx, ny) for nx, ny in cand if 0 <= nx < size and 0 <= ny < size]


def bfs_path(
    start: Coord,
    goal: Coord,
    size: int,
    passable: Callable[[Coord], bool],
) -> Optional[List[Coord]]:
    """Caminho com menor número de passos entre ``start`` e ``goal``.

    Args:
        start: Origem.
        goal: Destino.
        size: Lado do tabuleiro.
        passable: Predicado de transitabilidade (``start`` sempre permitido).

    Returns:
        Caminho (lista de coordenadas) ou ``None`` se inalcançável.
    """
    if start == goal:
        return [start]

    came_from: Dict[Coord, Coord] = {}
    seen = {start}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for nb in neighbors4(cur, size):
            if nb in seen:
                continue
            if nb != goal and not passable(nb):
                continue
            seen.add(nb)
            came_from[nb] = cur
            if nb == goal:
                return _reconstruct(came_from, nb)
            queue.append(nb)
    return None


def reachable(
    start: Coord,
    size: int,
    passable: Callable[[Coord], bool],
) -> set:
    """Conjunto de células alcançáveis a partir de ``start``."""
    seen = {start}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for nb in neighbors4(cur, size):
            if nb not in seen and passable(nb):
                seen.add(nb)
                queue.append(nb)
    return seen


def _reconstruct(came_from: Dict[Coord, Coord], current: Coord) -> List[Coord]:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path
