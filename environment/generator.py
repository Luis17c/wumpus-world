"""Geração procedural de mundos de Wumpus.

Regras garantidas:
    * A posição inicial ``(0, 0)`` é sempre segura (sem poço/wumpus) e também
      seus vizinhos imediatos não recebem wumpus (evita morte trivial no passo 1).
    * O ouro nunca nasce na posição inicial.
    * Densidade de poços configurável; número de wumpus configurável.
    * O mundo é sempre *solucionável* na prática (há caminho até o ouro por
      células não-letais); caso contrário, regenera.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

from .cell import Cell

Coord = Tuple[int, int]


class WorldGenerator:
    """Constrói a grade de células de acordo com parâmetros do jogo."""

    def __init__(
        self,
        size: int = 4,
        pit_probability: float = 0.18,
        num_wumpus: int = 1,
        seed: Optional[int] = None,
    ) -> None:
        """Inicializa o gerador.

        Args:
            size: Lado do tabuleiro (4 a 12).
            pit_probability: Probabilidade de cada célula (exceto seguras) ter poço.
            num_wumpus: Quantidade de wumpus a posicionar.
            seed: Semente para reprodutibilidade (None = aleatório).
        """
        if not 4 <= size <= 12:
            raise ValueError("O tamanho deve estar entre 4 e 12.")
        self.size = size
        self.pit_probability = pit_probability
        self.num_wumpus = max(1, num_wumpus)
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------ #
    # Utilidades geométricas
    # ------------------------------------------------------------------ #
    def neighbors(self, pos: Coord) -> List[Coord]:
        """Retorna os vizinhos ortogonais válidos de ``pos``."""
        x, y = pos
        candidates = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        return [(nx, ny) for nx, ny in candidates if 0 <= nx < self.size and 0 <= ny < self.size]

    # ------------------------------------------------------------------ #
    # Geração
    # ------------------------------------------------------------------ #
    def generate(self) -> Dict[Coord, Cell]:
        """Gera um mundo válido e retorna o mapa ``coord -> Cell``."""
        start = (0, 0)
        # "Zona segura" = a casa inicial e os vizinhos dela. O enunciado exige que
        # a posição inicial seja segura, então nunca colocamos poço/wumpus aqui.
        safe_zone = {start, *self.neighbors(start)}

        # Sorteamos um mundo e SÓ aceitamos se der pra chegar ao ouro por células
        # não-letais (mundo "solucionável"). Se o sorteio gerou algo impossível,
        # jogamos fora e tentamos de novo (até 200 vezes).
        for _ in range(200):
            grid = self._build(start, safe_zone)
            if self._has_safe_path_to_gold(grid, start):
                self._annotate_percepts(grid)  # calcula brisa/cheiro/brilho
                grid[start].visited = True
                return grid

        # Fallback extremamente improvável: mundo mínimo seguro.
        grid = {(x, y): Cell() for x in range(self.size) for y in range(self.size)}
        gx, gy = self.size - 1, self.size - 1
        grid[(gx, gy)].gold = True
        self._annotate_percepts(grid)
        grid[start].visited = True
        return grid

    def _build(self, start: Coord, safe_zone: set) -> Dict[Coord, Cell]:
        """Constrói uma instância candidata (pode não ser solucionável)."""
        grid: Dict[Coord, Cell] = {
            (x, y): Cell() for x in range(self.size) for y in range(self.size)
        }
        all_cells = list(grid.keys())

        # Poços
        for pos in all_cells:
            if pos in safe_zone:
                continue
            if self.rng.random() < self.pit_probability:
                grid[pos].pit = True

        # Wumpus: nunca em (0,0), nunca vizinho da origem, nunca sobre poço.
        wumpus_candidates = [
            pos for pos in all_cells if pos not in safe_zone and not grid[pos].pit
        ]
        self.rng.shuffle(wumpus_candidates)
        for pos in wumpus_candidates[: self.num_wumpus]:
            grid[pos].wumpus = True

        # Ouro: em qualquer célula que não seja a inicial. Pode coexistir com
        # perigo (torna o desafio mais interessante), mas preferimos célula
        # segura quando possível.
        gold_safe = [
            pos for pos in all_cells if pos != start and not grid[pos].is_lethal
        ]
        gold_pool = gold_safe or [pos for pos in all_cells if pos != start]
        grid[self.rng.choice(gold_pool)].gold = True
        return grid

    def _annotate_percepts(self, grid: Dict[Coord, Cell]) -> None:
        """Calcula brisa/cheiro/brilho a partir da verdade do mundo."""
        for pos, cell in grid.items():
            cell.glitter = cell.gold
            cell.breeze = any(grid[n].pit for n in self.neighbors(pos))
            cell.stench = any(grid[n].wumpus for n in self.neighbors(pos))

    def _has_safe_path_to_gold(self, grid: Dict[Coord, Cell], start: Coord) -> bool:
        """BFS por células não-letais verificando se o ouro é alcançável."""
        gold_pos = next((p for p, c in grid.items() if c.gold), None)
        if gold_pos is None:
            return False
        if grid[gold_pos].is_lethal:
            return False

        from collections import deque

        seen = {start}
        queue = deque([start])
        while queue:
            cur = queue.popleft()
            if cur == gold_pos:
                return True
            for nb in self.neighbors(cur):
                if nb not in seen and not grid[nb].is_lethal:
                    seen.add(nb)
                    queue.append(nb)
        return False
