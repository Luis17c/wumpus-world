"""Infraestrutura multiagente: uma verdade compartilhada e visões por agente.

Vários agentes habitam o **mesmo** mundo (mesmos poços, Wumpus e um único ouro),
mas cada um possui sua própria posição, flechas, pontuação e estado de vida. Para
reaproveitar o :class:`KnowledgeBasedAgent` sem modificá-lo, cada agente recebe
um :class:`AgentView` que expõe exatamente a mesma interface da classe
:class:`~environment.world.World`, porém delegando a *verdade* (grid, Wumpus,
ouro) a um :class:`SharedWorld` comum.

Interações globais (relevantes para cooperação/competição):
    * o **ouro é único**: quem pega primeiro o leva; os demais ficam sem;
    * matar um Wumpus afeta todos (o cheiro some para todos);
    * cada agente tem flechas e pontuação independentes.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Set, Tuple

from .cell import Cell
from .generator import WorldGenerator
from .world import Direction, Percept, StepResult

Coord = Tuple[int, int]


class SharedWorld:
    """Fonte da verdade compartilhada por todos os agentes (Wumpus estático)."""

    def __init__(self, size: int, pit_probability: float, num_wumpus: int,
                 seed: Optional[int] = None, moving_wumpus: bool = False,
                 wumpus_move_interval: int = 3, wumpus_stay_prob: float = 0.3) -> None:
        generator = WorldGenerator(size, pit_probability, num_wumpus, seed)
        self.grid: Dict[Coord, Cell] = generator.generate()
        self.size = size
        self.num_wumpus = num_wumpus
        self.moving_wumpus = moving_wumpus
        self.wumpus_move_interval = max(1, wumpus_move_interval)
        self.wumpus_stay_prob = wumpus_stay_prob

        self.gold_pos: Coord = next(p for p, c in self.grid.items() if c.gold)
        self.gold_taken: bool = False

        self.wumpuses: List[List] = [[p, True] for p, c in self.grid.items() if c.wumpus]
        self.dead_positions: Set[Coord] = set()
        self.wumpus_alive: Dict[Coord, bool] = {}

        self._move_counter = 0
        move_seed = None if seed is None else seed * 7919 + 13
        self._move_rng = random.Random(move_seed)

        self._sync()

    # ------------------------------------------------------------------ #
    def advance(self) -> bool:
        """Move os Wumpus (relógio global, dirigido pelo coordenador).

        Move a cada ``wumpus_move_interval`` chamadas (uma por rodada). Retorna
        True se algum Wumpus se deslocou. A detecção de agentes atingidos é feita
        pelo coordenador comparando as posições com ``wumpus_alive``.
        """
        if not self.moving_wumpus:
            return False
        self._move_counter += 1
        if self._move_counter % self.wumpus_move_interval != 0:
            return False
        moved = False
        for w in self.wumpuses:
            if not w[1]:
                continue
            if self._move_rng.random() < self.wumpus_stay_prob:
                continue
            opts = [n for n in self.neighbors(w[0]) if not self.grid[n].pit]
            if not opts:
                continue
            w[0] = self._move_rng.choice(opts)
            moved = True
        self._sync()
        return moved

    # ------------------------------------------------------------------ #
    def neighbors(self, pos: Coord) -> List[Coord]:
        x, y = pos
        cand = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        return [(nx, ny) for nx, ny in cand if self.in_bounds((nx, ny))]

    def in_bounds(self, pos: Coord) -> bool:
        x, y = pos
        return 0 <= x < self.size and 0 <= y < self.size

    def percepts_at(self, pos: Coord) -> List[Percept]:
        """Percepções da verdade do mundo na célula ``pos``."""
        cell = self.grid[pos]
        res: List[Percept] = []
        if cell.breeze:
            res.append(Percept.BREEZE)
        if cell.stench:  # _sync mantém o flag coerente com Wumpus vivos
            res.append(Percept.STENCH)
        if cell.gold and not self.gold_taken:
            res.append(Percept.GLITTER)
        return res

    def take_gold(self, pos: Coord) -> bool:
        """Tenta retirar o ouro em ``pos`` (global). True se obteve."""
        if pos == self.gold_pos and not self.gold_taken:
            self.gold_taken = True
            self.grid[self.gold_pos].gold = False
            self.grid[self.gold_pos].glitter = False
            return True
        return False

    def kill_first_on_ray(self, start: Coord, direction: Direction) -> Optional[Coord]:
        """Mata o primeiro Wumpus vivo na linha do tiro. Retorna a célula ou None."""
        dx, dy = direction.vector
        x, y = start
        x, y = x + dx, y + dy
        while self.in_bounds((x, y)):
            if self.wumpus_alive.get((x, y), False):
                for w in self.wumpuses:
                    if w[1] and w[0] == (x, y):
                        w[1] = False
                        break
                self.dead_positions.add((x, y))
                self._sync()
                return (x, y)
            x, y = x + dx, y + dy
        return None

    def _sync(self) -> None:
        """Recalcula flags do grid, ``wumpus_alive`` e cheiro a partir das posições."""
        for cell in self.grid.values():
            cell.wumpus = False
        self.wumpus_alive = {}
        for pos, alive in self.wumpuses:
            self.grid[pos].wumpus = True
            self.wumpus_alive[pos] = bool(alive) or self.wumpus_alive.get(pos, False)
        for pos in self.dead_positions:
            self.grid[pos].wumpus = True
            self.wumpus_alive.setdefault(pos, False)
        for pos, cell in self.grid.items():
            cell.stench = any(self.wumpus_alive.get(n, False) for n in self.neighbors(pos))


class AgentView:
    """Visão individual do mundo para um agente (mesma API de ``World``)."""

    def __init__(self, shared: SharedWorld, agent_id: int, color: Tuple[int, int, int],
                 num_arrows: Optional[int] = None, start: Coord = (0, 0)) -> None:
        self.shared = shared
        self.id = agent_id
        self.color = color

        # Espelha atributos lidos pelo agente/GUI.
        self.size = shared.size
        self.num_wumpus = shared.num_wumpus
        self.moving_wumpus = shared.moving_wumpus
        self.wumpus_stay_prob = shared.wumpus_stay_prob
        self.grid = shared.grid
        self.wumpuses = shared.wumpuses

        # Estado individual.
        self.agent_pos: Coord = start
        self.agent_dir: Direction = Direction.EAST
        self.has_gold: bool = False
        self.alive: bool = True
        self.escaped: bool = False
        self.arrows: int = num_arrows if num_arrows is not None else shared.num_wumpus
        self.score: int = 0
        self.steps: int = 0

    # ------------------------------------------------------------------ #
    @property
    def wumpus_alive(self) -> Dict[Coord, bool]:
        return self.shared.wumpus_alive

    def neighbors(self, pos: Coord) -> List[Coord]:
        return self.shared.neighbors(pos)

    def in_bounds(self, pos: Coord) -> bool:
        return self.shared.in_bounds(pos)

    def current_percepts(self) -> List[Percept]:
        res = self.shared.percepts_at(self.agent_pos)
        if self.has_gold:
            res = [p for p in res if p is not Percept.GLITTER]
        return res

    # ------------------------------------------------------------------ #
    def move_to(self, target: Coord) -> StepResult:
        if target not in self.neighbors(self.agent_pos):
            return StepResult(percepts=[Percept.BUMP], alive=self.alive,
                              has_gold=self.has_gold,
                              message=f"Movimento inválido para {target}.")
        dx, dy = target[0] - self.agent_pos[0], target[1] - self.agent_pos[1]
        for d in Direction:
            if d.vector == (dx, dy):
                self.agent_dir = d
                break
        self.agent_pos = target
        self.steps += 1
        self.score -= 1
        cell = self.shared.grid[target]
        if cell.pit:
            self.alive = False
            self.score -= 1000
            return StepResult(alive=False, has_gold=self.has_gold,
                              message=f"Agente {self.id} caiu em um poço em {target}.")
        if self.shared.wumpus_alive.get(target, False):
            self.alive = False
            self.score -= 1000
            return StepResult(alive=False, has_gold=self.has_gold,
                              message=f"Agente {self.id} foi devorado pelo Wumpus em {target}.")
        return StepResult(percepts=self.current_percepts(), alive=True,
                          has_gold=self.has_gold, message=f"Agente {self.id} moveu para {target}.")

    def grab(self) -> StepResult:
        if not self.has_gold and self.shared.take_gold(self.agent_pos):
            self.has_gold = True
            self.score += 1000
            return StepResult(percepts=self.current_percepts(), alive=True, has_gold=True,
                              message=f"Agente {self.id} coletou o ouro! (+1000)")
        return StepResult(percepts=self.current_percepts(), alive=True, has_gold=self.has_gold,
                          message="Nada para pegar aqui.")

    def shoot(self, direction: Direction) -> StepResult:
        if self.arrows <= 0:
            return StepResult(percepts=self.current_percepts(), alive=True,
                              has_gold=self.has_gold, message="Sem flechas.")
        self.arrows -= 1
        self.score -= 10
        self.steps += 1
        killed = self.shared.kill_first_on_ray(self.agent_pos, direction)
        if killed is not None:
            return StepResult(percepts=self.current_percepts() + [Percept.SCREAM], alive=True,
                              has_gold=self.has_gold, scream=True,
                              message=f"Agente {self.id} matou o Wumpus em {killed}!")
        return StepResult(percepts=self.current_percepts(), alive=True, has_gold=self.has_gold,
                          message=f"Flecha do agente {self.id} não atingiu nada.")

    def climb(self) -> StepResult:
        if self.agent_pos == (0, 0):
            self.escaped = True
            return StepResult(alive=True, has_gold=self.has_gold, escaped=True,
                              message=(f"Agente {self.id} saiu com o ouro!" if self.has_gold
                                       else f"Agente {self.id} saiu sem o ouro."))
        return StepResult(percepts=self.current_percepts(), alive=True, has_gold=self.has_gold,
                          message="Só é possível sair em (0,0).")

    def advance(self) -> Dict[str, object]:
        """Sem efeito: o relógio do Wumpus é global e dirigido pelo coordenador."""
        return {"moved": False, "killed_agent": False}
