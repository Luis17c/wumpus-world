"""Base de Conhecimento (KB) explícita do agente.

A KB é a *memória* persistente do agente durante a execução. Ela armazena
apenas o que foi percebido ou deduzido — nunca a verdade do mundo. Todos os
conjuntos são mantidos explicitamente para que a interface possa exibi-los em
tempo real, tornando o raciocínio do agente transparente.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

Coord = Tuple[int, int]


@dataclass
class Observation:
    """Percepções registradas em uma célula visitada."""

    breeze: bool = False
    stench: bool = False
    glitter: bool = False


@dataclass
class Decision:
    """Uma entrada no histórico de decisões (para logs e replay)."""

    step: int
    position: Coord
    action: str
    target: Optional[Coord]
    justification: str


class KnowledgeBase:
    """Conhecimento simbólico e probabilístico acumulado pelo agente."""

    def __init__(self, size: int) -> None:
        """Inicializa a KB para um tabuleiro ``size`` x ``size``."""
        self.size = size

        # Conjuntos simbólicos explícitos (exigidos pelo enunciado).
        self.visited_cells: Set[Coord] = set()
        self.safe_cells: Set[Coord] = set()
        self.possible_pits: Set[Coord] = set()
        self.possible_wumpus: Set[Coord] = set()
        self.confirmed_pits: Set[Coord] = set()
        self.confirmed_wumpus: Set[Coord] = set()
        self.frontier_cells: Set[Coord] = set()

        # Observações por célula e mapas de risco probabilístico.
        self.observations: Dict[Coord, Observation] = {}
        self.pit_prob: Dict[Coord, float] = {}
        self.wumpus_prob: Dict[Coord, float] = {}

        # Histórico para logs explicáveis e replay.
        self.decision_history: List[Decision] = []

        # Estado auxiliar.
        self.dead_wumpus: Set[Coord] = set()  # células com wumpus comprovadamente morto
        self.wumpus_killed: int = 0            # nº de wumpus abatidos (para o prior)
        self.gold_grabbed: bool = False

    # ------------------------------------------------------------------ #
    # Atualização básica
    # ------------------------------------------------------------------ #
    def record_visit(self, pos: Coord, obs: Observation) -> None:
        """Registra a visita a ``pos`` e suas percepções."""
        self.visited_cells.add(pos)
        self.safe_cells.add(pos)  # se visitamos e sobrevivemos, é segura
        self.observations[pos] = obs
        # uma célula visitada nunca é "possível perigo"
        self.possible_pits.discard(pos)
        self.possible_wumpus.discard(pos)
        self.confirmed_pits.discard(pos)
        self.confirmed_wumpus.discard(pos)
        self.pit_prob[pos] = 0.0
        self.wumpus_prob[pos] = 0.0

    def all_cells(self) -> List[Coord]:
        return [(x, y) for x in range(self.size) for y in range(self.size)]

    def neighbors(self, pos: Coord) -> List[Coord]:
        x, y = pos
        cand = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        return [(nx, ny) for nx, ny in cand if 0 <= nx < self.size and 0 <= ny < self.size]

    def log_decision(
        self, step: int, pos: Coord, action: str, target: Optional[Coord], why: str
    ) -> None:
        """Adiciona uma decisão ao histórico."""
        self.decision_history.append(Decision(step, pos, action, target, why))

    # ------------------------------------------------------------------ #
    # Consultas de alto nível
    # ------------------------------------------------------------------ #
    def is_known_safe(self, pos: Coord) -> bool:
        return pos in self.safe_cells

    def unvisited_safe(self) -> List[Coord]:
        """Células seguras conhecidas que ainda não foram visitadas."""
        return [p for p in self.safe_cells if p not in self.visited_cells]

    def risk_of(self, pos: Coord) -> float:
        """Risco combinado de uma célula: chance de morrer se eu entrar nela.

        Uma célula é perigosa se tiver poço OU wumpus. Então calculo assim:
        - chance de NÃO ter poço   = (1 - prob_poço)
        - chance de NÃO ter wumpus = (1 - prob_wumpus)
        - chance de estar segura   = multiplico as duas (são perigos independentes)
        - risco = 1 - (chance de estar segura)
        Se a célula já é comprovadamente segura, o risco é 0.
        """
        if pos in self.safe_cells:
            return 0.0
        pp = self.pit_prob.get(pos, 0.0)      # probabilidade de poço
        wp = self.wumpus_prob.get(pos, 0.0)   # probabilidade de wumpus
        return 1.0 - (1.0 - pp) * (1.0 - wp)

    def snapshot(self) -> Dict[str, object]:
        """Cópia leve do estado simbólico — útil para a interface/replay."""
        return {
            "visited": sorted(self.visited_cells),
            "safe": sorted(self.safe_cells),
            "possible_pits": sorted(self.possible_pits),
            "possible_wumpus": sorted(self.possible_wumpus),
            "confirmed_pits": sorted(self.confirmed_pits),
            "confirmed_wumpus": sorted(self.confirmed_wumpus),
            "frontier": sorted(self.frontier_cells),
        }
