"""O ambiente do Mundo de Wumpus.

A classe :class:`World` é a *fonte da verdade* e o árbitro das regras. Ela
expõe ao agente apenas o que um sensor real ofereceria — as percepções da
célula atual — e processa as ações (mover, atirar, pegar, sair) atualizando o
estado do jogo. Nenhuma lógica de IA vive aqui.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from .cell import Cell
from .generator import WorldGenerator

Coord = Tuple[int, int]


class Direction(Enum):
    """Direções cardeais (vetor em coordenadas de grade x, y)."""

    EAST = (1, 0)
    WEST = (-1, 0)
    NORTH = (0, 1)
    SOUTH = (0, -1)

    @property
    def vector(self) -> Coord:
        return self.value


class Percept(Enum):
    """Percepções possíveis em uma célula."""

    BREEZE = "breeze"
    STENCH = "stench"
    GLITTER = "glitter"
    BUMP = "bump"  # tentou sair do tabuleiro
    SCREAM = "scream"  # um wumpus morreu nesta rodada


@dataclass
class StepResult:
    """Resultado de uma ação aplicada ao mundo."""

    percepts: List[Percept] = field(default_factory=list)
    reward: int = 0
    alive: bool = True
    has_gold: bool = False
    escaped: bool = False
    scream: bool = False
    message: str = ""


class World:
    """Mantém o estado do jogo e aplica as regras do Mundo de Wumpus."""

    def __init__(
        self,
        size: int = 4,
        pit_probability: float = 0.18,
        num_wumpus: int = 1,
        num_arrows: Optional[int] = None,
        seed: Optional[int] = None,
        moving_wumpus: bool = False,
        wumpus_move_interval: int = 3,
        wumpus_stay_prob: float = 0.5,
    ) -> None:
        """Cria e popula um novo mundo.

        Args:
            size: Lado do tabuleiro.
            pit_probability: Densidade de poços.
            num_wumpus: Quantidade de wumpus.
            num_arrows: Flechas disponíveis (padrão = num_wumpus).
            seed: Semente de geração.
            moving_wumpus: Se True, os Wumpus se movimentam pela caverna.
            wumpus_move_interval: A cada quantos turnos do agente o Wumpus se move.
            wumpus_stay_prob: Probabilidade de o Wumpus ficar parado num turno de
                movimento.
        """
        self.size = size
        self.num_wumpus = num_wumpus
        generator = WorldGenerator(size, pit_probability, num_wumpus, seed)
        self.grid: Dict[Coord, Cell] = generator.generate()

        self.agent_pos: Coord = (0, 0)
        self.agent_dir: Direction = Direction.EAST
        self.has_gold: bool = False
        self.alive: bool = True
        self.escaped: bool = False
        self.arrows: int = num_arrows if num_arrows is not None else num_wumpus
        self.score: int = 0
        self.steps: int = 0

        self.gold_pos: Coord = next(p for p, c in self.grid.items() if c.gold)

        # Representação de Wumpus como lista mutável de [posição, vivo], para
        # permitir movimentação. ``wumpus_alive`` e os flags do grid são
        # derivados e mantidos em sincronia por ``_sync_wumpus``.
        self.wumpuses: List[List] = [
            [p, True] for p, c in self.grid.items() if c.wumpus
        ]
        self.dead_positions: Set[Coord] = set()
        self.wumpus_alive: Dict[Coord, bool] = {}

        # Movimento
        self.moving_wumpus = moving_wumpus
        self.wumpus_move_interval = max(1, wumpus_move_interval)
        self.wumpus_stay_prob = wumpus_stay_prob
        self._move_counter = 0
        move_seed = None if seed is None else seed * 7919 + 13
        self._move_rng = random.Random(move_seed)

        self._sync_wumpus()

    # ------------------------------------------------------------------ #
    # Consultas
    # ------------------------------------------------------------------ #
    def neighbors(self, pos: Coord) -> List[Coord]:
        x, y = pos
        cand = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        return [(nx, ny) for nx, ny in cand if self.in_bounds((nx, ny))]

    def in_bounds(self, pos: Coord) -> bool:
        x, y = pos
        return 0 <= x < self.size and 0 <= y < self.size

    def current_percepts(self) -> List[Percept]:
        """Percepções sentidas na célula atual do agente."""
        cell = self.grid[self.agent_pos]
        result: List[Percept] = []
        if cell.breeze:
            result.append(Percept.BREEZE)
        if cell.stench and self._stench_still_active(self.agent_pos):
            result.append(Percept.STENCH)
        if cell.glitter and not self.has_gold:
            result.append(Percept.GLITTER)
        return result

    def _stench_still_active(self, pos: Coord) -> bool:
        """O cheiro só persiste se algum wumpus vizinho continua vivo."""
        return any(self.wumpus_alive.get(n, False) for n in self.neighbors(pos))

    # ------------------------------------------------------------------ #
    # Ações
    # ------------------------------------------------------------------ #
    def move_to(self, target: Coord) -> StepResult:
        """Move o agente para uma célula adjacente e resolve consequências.

        Args:
            target: Célula de destino (deve ser adjacente à posição atual).

        Returns:
            StepResult descrevendo percepções, recompensa e estado.
        """
        if target not in self.neighbors(self.agent_pos):
            return StepResult(
                percepts=[Percept.BUMP],
                reward=0,
                alive=self.alive,
                has_gold=self.has_gold,
                message=f"Movimento inválido para {target} (não adjacente).",
            )

        # atualiza direção
        dx, dy = target[0] - self.agent_pos[0], target[1] - self.agent_pos[1]
        for d in Direction:
            if d.vector == (dx, dy):
                self.agent_dir = d
                break

        self.agent_pos = target
        self.steps += 1
        self.score -= 1  # cada passo custa 1 ponto (incentiva caminhos curtos)
        cell = self.grid[target]
        cell.visited = True

        # Aqui o "juiz" verifica se o agente morreu ao entrar na célula.
        # Cair num poço = morte e -1000 pontos.
        if cell.pit:
            self.alive = False
            self.score -= 1000
            return StepResult(
                percepts=[], reward=-1000, alive=False, has_gold=self.has_gold,
                message=f"O agente caiu em um poço em {target}. Fim de jogo.",
            )
        # Entrar numa célula com Wumpus VIVO = morte e -1000 pontos.
        if cell.wumpus and self.wumpus_alive.get(target, False):
            self.alive = False
            self.score -= 1000
            return StepResult(
                percepts=[], reward=-1000, alive=False, has_gold=self.has_gold,
                message=f"O agente foi devorado pelo Wumpus em {target}. Fim de jogo.",
            )

        return StepResult(
            percepts=self.current_percepts(), reward=-1, alive=True,
            has_gold=self.has_gold,
            message=f"Agente moveu para {target}.",
        )

    def grab(self) -> StepResult:
        """Tenta pegar o ouro na célula atual."""
        cell = self.grid[self.agent_pos]
        if cell.gold and not self.has_gold:
            self.has_gold = True
            cell.gold = False
            cell.glitter = False
            self.score += 1000
            return StepResult(
                percepts=self.current_percepts(), reward=1000, alive=True,
                has_gold=True, message=f"Ouro coletado em {self.agent_pos}! (+1000)",
            )
        return StepResult(
            percepts=self.current_percepts(), alive=True, has_gold=self.has_gold,
            message="Nada para pegar aqui.",
        )

    def shoot(self, direction: Direction) -> StepResult:
        """Dispara uma flecha em linha reta na direção dada.

        A flecha viaja até a borda; se atingir um wumpus vivo, ele morre e um
        grito (scream) é percebido. Cada disparo custa 10 pontos.
        """
        if self.arrows <= 0:
            return StepResult(
                percepts=self.current_percepts(), alive=True, has_gold=self.has_gold,
                message="Sem flechas disponíveis.",
            )

        self.arrows -= 1
        self.score -= 10
        self.steps += 1
        dx, dy = direction.vector
        x, y = self.agent_pos
        x, y = x + dx, y + dy
        killed: Optional[Coord] = None
        while self.in_bounds((x, y)):
            if self.wumpus_alive.get((x, y), False):
                # mata o primeiro Wumpus vivo encontrado na linha
                for w in self.wumpuses:
                    if w[1] and w[0] == (x, y):
                        w[1] = False
                        break
                self.dead_positions.add((x, y))
                killed = (x, y)
                break
            x, y = x + dx, y + dy

        if killed is not None:
            self._sync_wumpus()
            return StepResult(
                percepts=self.current_percepts() + [Percept.SCREAM], alive=True,
                has_gold=self.has_gold, scream=True,
                message=f"A flecha matou o Wumpus em {killed}! (grito ouvido)",
            )
        return StepResult(
            percepts=self.current_percepts(), alive=True, has_gold=self.has_gold,
            message=f"A flecha voou para {direction.name} sem atingir nada.",
        )

    def climb(self) -> StepResult:
        """Tenta sair da caverna (válido apenas em (0,0))."""
        if self.agent_pos == (0, 0):
            self.escaped = True
            bonus = 0
            return StepResult(
                percepts=[], alive=True, has_gold=self.has_gold, escaped=True,
                reward=bonus,
                message=(
                    "Agente saiu da caverna COM o ouro. Missão cumprida!"
                    if self.has_gold
                    else "Agente saiu da caverna sem o ouro."
                ),
            )
        return StepResult(
            percepts=self.current_percepts(), alive=True, has_gold=self.has_gold,
            message="Só é possível sair em (0,0).",
        )

    # ------------------------------------------------------------------ #
    # Movimentação do Wumpus
    # ------------------------------------------------------------------ #
    def advance(self) -> Dict[str, object]:
        """Avança o relógio do mundo: move os Wumpus quando for a hora.

        Chamado pelo driver após cada ação do agente. Só move os Wumpus a cada
        ``wumpus_move_interval`` turnos. Um Wumpus que se desloca para a célula
        do agente o devora.

        Returns:
            Dicionário com ``moved`` (houve movimento) e ``killed_agent``.
        """
        if not self.moving_wumpus or not self.alive or self.escaped:
            return {"moved": False, "killed_agent": False}

        self._move_counter += 1
        if self._move_counter % self.wumpus_move_interval != 0:
            return {"moved": False, "killed_agent": False}

        moved = False
        for w in self.wumpuses:
            if not w[1]:  # morto não se move
                continue
            if self._move_rng.random() < self.wumpus_stay_prob:
                continue
            # move para um vizinho sem poço (o Wumpus não se suicida)
            options = [n for n in self.neighbors(w[0]) if not self.grid[n].pit]
            if not options:
                continue
            w[0] = self._move_rng.choice(options)
            moved = True

        self._sync_wumpus()

        killed_agent = self.wumpus_alive.get(self.agent_pos, False)
        if killed_agent:
            self.alive = False
            self.score -= 1000
        return {"moved": moved, "killed_agent": killed_agent}

    # ------------------------------------------------------------------ #
    # Internos
    # ------------------------------------------------------------------ #
    def _sync_wumpus(self) -> None:
        """Sincroniza flags do grid, ``wumpus_alive`` e o cheiro com as posições."""
        for cell in self.grid.values():
            cell.wumpus = False
        self.wumpus_alive = {}

        for pos, alive in self.wumpuses:
            self.grid[pos].wumpus = True
            if alive:
                self.wumpus_alive[pos] = True
            else:
                self.wumpus_alive.setdefault(pos, False)
        for pos in self.dead_positions:
            self.grid[pos].wumpus = True
            self.wumpus_alive.setdefault(pos, False)

        # cheiro considera apenas Wumpus vivos
        for pos, cell in self.grid.items():
            cell.stench = any(self.wumpus_alive.get(n, False) for n in self.neighbors(pos))
