"""Busca A* sobre a grade do Mundo de Wumpus.

O planejador trabalha apenas com o conhecimento do agente: recebe um conjunto
de células *permitidas* (tipicamente as células seguras conhecidas) e encontra
o caminho de menor custo entre dois pontos. Distância de Manhattan é uma
heurística admissível (nunca superestima) numa grade com movimentos unitários
ortogonais, garantindo a otimalidade do A*.
"""

from __future__ import annotations

import heapq
from typing import Callable, Dict, List, Optional, Set, Tuple

Coord = Tuple[int, int]


def manhattan(a: Coord, b: Coord) -> int:
    """Heurística admissível: distância de Manhattan entre ``a`` e ``b``."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def neighbors4(pos: Coord, size: int) -> List[Coord]:
    """Vizinhos ortogonais dentro dos limites do tabuleiro."""
    x, y = pos
    cand = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
    return [(nx, ny) for nx, ny in cand if 0 <= nx < size and 0 <= ny < size]


def astar(
    start: Coord,
    goal: Coord,
    size: int,
    passable: Callable[[Coord], bool],
    cost: Optional[Callable[[Coord], float]] = None,
) -> Optional[List[Coord]]:
    """Encontra o caminho ótimo de ``start`` a ``goal``.

    Args:
        start: Célula de origem.
        goal: Célula de destino.
        size: Lado do tabuleiro.
        passable: Predicado que diz se uma célula pode ser pisada. O ``start``
            é sempre considerado transitável (o agente já está nele).
        cost: Custo opcional por entrar numa célula (padrão 1.0 por passo).
            Permite penalizar células de risco sem proibi-las.

    Returns:
        Lista de coordenadas de ``start`` até ``goal`` (inclusive), ou ``None``
        se não houver caminho.
    """
    if start == goal:
        return [start]

    # custo de entrar numa célula (por padrão 1 por passo).
    cost_fn = cost or (lambda _c: 1.0)

    # COMO O A* FUNCIONA (resumo):
    # O A* sempre expande primeiro a célula que parece mais promissora, medida por
    #   f(célula) = g + h
    #   g = quanto já andei de verdade desde o início até essa célula;
    #   h = estimativa (chute otimista) de quanto falta até o objetivo.
    # Aqui o h é a distância de Manhattan. Como ela NUNCA superestima a distância
    # real (numa grade só dá pra andar em linha reta), o A* garante achar o caminho
    # mais curto. Essa é a famosa "heurística admissível".

    # open_heap = fila de prioridade (min-heap): tira sempre o menor f primeiro.
    # Guardo (f, contador, célula). O contador serve só de desempate estável.
    open_heap: List[Tuple[float, int, Coord]] = []
    counter = 0
    heapq.heappush(open_heap, (manhattan(start, goal), counter, start))
    came_from: Dict[Coord, Coord] = {}      # de onde cheguei em cada célula (p/ refazer o caminho)
    g_score: Dict[Coord, float] = {start: 0.0}  # melhor custo real conhecido até cada célula
    closed: Set[Coord] = set()              # células já finalizadas (não revisito)

    while open_heap:
        # pego a célula de menor f (mais promissora) ainda na fila.
        _, _, current = heapq.heappop(open_heap)
        if current == goal:
            # cheguei: refaço o caminho de trás pra frente usando came_from.
            return _reconstruct(came_from, current)
        if current in closed:
            continue  # já tratei essa com um caminho melhor; ignoro a repetida
        closed.add(current)

        # tento ir para cada vizinho (cima/baixo/esquerda/direita).
        for nb in neighbors4(current, size):
            # não passo por células que o chamador não permitiu (ex.: inseguras).
            if nb != start and nb != goal and not passable(nb):
                continue
            if nb == goal and not passable(goal):
                continue
            # custo de chegar no vizinho passando por aqui.
            tentative = g_score[current] + cost_fn(nb)
            # se esse caminho até o vizinho for melhor do que eu já conhecia...
            if tentative < g_score.get(nb, float("inf")):
                came_from[nb] = current          # ...anoto que vim de 'current'
                g_score[nb] = tentative          # ...guardo o novo melhor custo
                counter += 1
                f = tentative + manhattan(nb, goal)  # f = g + h
                heapq.heappush(open_heap, (f, counter, nb))  # coloco na fila

    return None  # esvaziei a fila sem achar: não existe caminho permitido


def _reconstruct(came_from: Dict[Coord, Coord], current: Coord) -> List[Coord]:
    """Reconstrói o caminho a partir do mapa de predecessores."""
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path
