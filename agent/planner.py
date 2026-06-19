"""Planejamento de caminhos e seleção de alvos.

O planejador traduz o conhecimento da KB em rotas concretas usando A*. Ele
nunca planeja sobre células letais conhecidas e prefere rotas por células
seguras; quando precisa assumir risco, penaliza (mas não proíbe) células
arriscadas via função de custo.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

from search.astar import astar
from .knowledge_base import KnowledgeBase

Coord = Tuple[int, int]


class Planner:
    """Constrói planos de movimento a partir da KB."""

    def __init__(self, size: int) -> None:
        self.size = size

    # ------------------------------------------------------------------ #
    def safe_path(self, kb: KnowledgeBase, start: Coord, goal: Coord) -> Optional[List[Coord]]:
        """Caminho que passa apenas por células seguras conhecidas."""
        passable = lambda c: c in kb.safe_cells
        return astar(start, goal, self.size, passable)

    def risk_aware_path(
        self, kb: KnowledgeBase, start: Coord, goal: Coord, max_risk: float = 0.99
    ) -> Optional[List[Coord]]:
        """Caminho que pode atravessar células de risco, penalizando-as.

        Células com risco acima de ``max_risk`` (ou confirmadas letais) são
        intransponíveis; as demais recebem custo proporcional ao risco.
        """
        def passable(c: Coord) -> bool:
            if c in kb.confirmed_pits or c in kb.confirmed_wumpus:
                return False
            return kb.risk_of(c) <= max_risk

        def cost(c: Coord) -> float:
            # custo base 1 + forte penalização pelo risco
            return 1.0 + 25.0 * kb.risk_of(c)

        return astar(start, goal, self.size, passable, cost)

    # ------------------------------------------------------------------ #
    def choose_exploration_target(
        self, kb: KnowledgeBase, start: Coord
    ) -> Optional[Tuple[Coord, List[Coord], str]]:
        """Escolhe a próxima célula segura não visitada a explorar.

        Estratégia (em ordem de prioridade):
            1. Células SEGURAS não visitadas, ordenadas por distância (A*).

        Returns:
            Tupla ``(alvo, caminho, justificativa)`` ou ``None`` se não houver
            célula segura inexplorada alcançável.
        """
        candidates = kb.unvisited_safe()
        best: Optional[Tuple[int, Coord, List[Coord]]] = None
        for target in candidates:
            path = self.safe_path(kb, start, target)
            if path is None:
                continue
            dist = len(path)
            if best is None or dist < best[0]:
                best = (dist, target, path)
        if best is None:
            return None
        _, target, path = best
        why = (
            f"Movendo para {target} porque é uma célula segura ainda não "
            f"explorada (caminho seguro de {len(path) - 1} passo(s) via A*)."
        )
        return target, path, why

    def choose_risky_target(
        self, kb: KnowledgeBase, start: Coord, risk_budget: float = 0.45
    ) -> Optional[Tuple[Coord, List[Coord], str]]:
        """Quando não há célula 100% segura, escolhe a fronteira de MENOR risco.

        Só aceita arriscar se o risco da célula estiver dentro de ``risk_budget``
        (padrão 35%). Esse limite evita que o agente "desista cedo demais": em
        vez de voltar pra casa, ele dá um passo calculado na célula menos
        arriscada para continuar explorando rumo ao ouro. Acima do limite, ele
        prefere preservar a pontuação a apostar alto.
        """
        frontier = [
            c for c in kb.frontier_cells
            if c not in kb.confirmed_pits and c not in kb.confirmed_wumpus
        ]
        ranked = sorted(frontier, key=lambda c: (kb.risk_of(c), _manhattan(start, c)))
        for target in ranked:
            risk = kb.risk_of(target)
            if risk > risk_budget:
                break
            path = self.risk_aware_path(kb, start, target)
            if path is None:
                continue
            why = (
                f"Nenhuma célula 100% segura disponível. Assumindo risco "
                f"calculado em {target} (risco={risk:.0%}: poço={kb.pit_prob.get(target,0):.0%}, "
                f"wumpus={kb.wumpus_prob.get(target,0):.0%}) — menor risco da fronteira."
            )
            return target, path, why
        return None


def _manhattan(a: Coord, b: Coord) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])
