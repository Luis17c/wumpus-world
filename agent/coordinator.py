"""Coordenação de múltiplos agentes (cooperativo e competitivo).

Orquestra vários :class:`KnowledgeBasedAgent` sobre um :class:`SharedWorld`,
alternando turnos. Dois modos:

* **Cooperativo** — os agentes formam uma equipe e **compartilham conhecimento**:
  as observações (brisa/cheiro/brilho) e as células já exploradas por qualquer
  membro são fundidas na KB de todos. Como os Wumpus e poços são estáticos, esse
  compartilhamento é logicamente válido (*sound*). O efeito é uma exploração mais
  rápida e segura, com divisão natural do território (ninguém reexplora o que a
  equipe já cobriu). A equipe vence se **qualquer** agente sair com o ouro.

* **Competitivo** — cada agente raciocina de forma independente (sem partilha) e
  todos disputam o **ouro único**. Vence quem sair da caverna com o ouro.

Os agentes não são modificados: recebem uma :class:`AgentView` no lugar de um
``World`` e operam normalmente.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from environment.multiworld import AgentView, SharedWorld

from .agent import AgentTurn, KnowledgeBasedAgent
from .knowledge_base import Observation

Coord = Tuple[int, int]

# Paleta de cores distintas por agente.
AGENT_COLORS: List[Tuple[int, int, int]] = [
    (60, 150, 240),   # azul
    (240, 130, 60),   # laranja
    (110, 210, 130),  # verde
    (210, 110, 220),  # roxo
]


@dataclass
class AgentStatus:
    """Estado resumido de um agente para o placar."""

    agent_id: int
    color: Tuple[int, int, int]
    score: int
    steps: int
    arrows: int
    has_gold: bool
    alive: bool
    escaped: bool
    finished: bool
    intent: str

    @property
    def label(self) -> str:
        if not self.alive:
            return "MORTO"
        if self.escaped and self.has_gold:
            return "SAIU C/ OURO"
        if self.escaped:
            return "SAIU"
        if self.finished:
            return "ENCERRADO"
        if self.has_gold:
            return "COM OURO"
        return "EXPLORANDO"


class MultiAgentGame:
    """Gerencia uma partida com múltiplos agentes."""

    def __init__(self, size: int = 6, pit_probability: float = 0.12,
                 num_wumpus: int = 1, num_agents: int = 2, cooperative: bool = True,
                 num_arrows: Optional[int] = None, seed: Optional[int] = None,
                 moving_wumpus: bool = False, wumpus_move_interval: int = 3,
                 wumpus_stay_prob: float = 0.3) -> None:
        """Cria o mundo compartilhado e os agentes.

        Args:
            size: Lado do tabuleiro.
            pit_probability: Densidade de poços.
            num_wumpus: Número de Wumpus.
            num_agents: Quantidade de agentes (2 a 4).
            cooperative: True = equipe cooperativa; False = competição.
            num_arrows: Flechas por agente (padrão = nº de Wumpus).
            seed: Semente de geração.
            moving_wumpus: Se True, os Wumpus se movimentam (relógio global).
            wumpus_move_interval: A cada quantas rodadas o Wumpus se move.
            wumpus_stay_prob: Probabilidade de o Wumpus ficar parado.
        """
        self.cooperative = cooperative
        self.shared = SharedWorld(
            size, pit_probability, num_wumpus, seed,
            moving_wumpus=moving_wumpus, wumpus_move_interval=wumpus_move_interval,
            wumpus_stay_prob=wumpus_stay_prob)
        n = max(2, min(4, num_agents))
        self.views: List[AgentView] = [
            AgentView(self.shared, i, AGENT_COLORS[i], num_arrows) for i in range(n)
        ]
        self.agents: List[KnowledgeBasedAgent] = [
            KnowledgeBasedAgent(v, pit_prior=pit_probability) for v in self.views
        ]
        self.last_turns: List[Optional[AgentTurn]] = [None] * n
        self.turn_index = 0
        self.rounds = 0
        self._acted: set = set()

        if self.cooperative:
            self._share_knowledge()

    # ------------------------------------------------------------------ #
    # Avanço da simulação
    # ------------------------------------------------------------------ #
    def active(self, i: int) -> bool:
        """True se o agente ``i`` ainda pode agir."""
        ag = self.agents[i]
        return ag.world.alive and not ag.world.escaped and not ag.finished

    @property
    def finished(self) -> bool:
        return not any(self.active(i) for i in range(len(self.agents)))

    def step_once(self) -> Optional[Tuple[int, AgentTurn]]:
        """Avança o próximo agente ativo em uma ação. Retorna (id, turno)."""
        n = len(self.agents)
        for k in range(n):
            i = (self.turn_index + k) % n
            if self.active(i):
                turn = self.agents[i].step()
                self.last_turns[i] = turn
                self.turn_index = (i + 1) % n
                self._acted.add(i)

                # Fim de rodada = todos os agentes ainda ativos já agiram.
                active_ids = {j for j in range(n) if self.active(j)}
                if active_ids and active_ids <= self._acted:
                    self.rounds += 1
                    self._world_clock()
                    self._acted = set()

                if self.cooperative:
                    self._share_knowledge()
                return i, turn
        return None

    # ------------------------------------------------------------------ #
    # Relógio global do mundo (movimento do Wumpus no modo móvel)
    # ------------------------------------------------------------------ #
    def _world_clock(self) -> None:
        """Avança o mundo uma vez por rodada: move o Wumpus e atualiza os filtros."""
        if not self.shared.moving_wumpus:
            return
        moved = self.shared.advance()
        # Agentes pegos por um Wumpus que se moveu para sua célula morrem.
        for v, ag in zip(self.views, self.agents):
            if v.alive and not v.escaped and self.shared.wumpus_alive.get(v.agent_pos, False):
                v.alive = False
                v.score -= 1000
                ag.finished = True
                self.last_turns[v.id] = AgentTurn(
                    "eaten", f"Agente {v.id} foi alcançado por um Wumpus em movimento!",
                    ag.intent, done=True, dead=True)
        # Atualiza o filtro Bayesiano de cada agente sobrevivente.
        for ag in self.agents:
            ag.notify_world_advanced(moved)

    # ------------------------------------------------------------------ #
    # Compartilhamento de conhecimento (modo cooperativo)
    # ------------------------------------------------------------------ #
    def _share_knowledge(self) -> None:
        """Funde observações e células exploradas de toda a equipe em cada KB.

        Válido porque o mundo é estático: se um colega percebeu brisa/cheiro numa
        célula (estando vivo nela), essa informação é verdadeira para todos, e a
        célula é segura para qualquer membro.
        """
        shared_obs: Dict[Coord, Observation] = {}
        shared_visited: set = set()
        for ag in self.agents:
            shared_visited |= ag.kb.visited_cells
            for cell, obs in ag.kb.observations.items():
                shared_obs.setdefault(cell, obs)

        for ag in self.agents:
            changed = False
            for cell, obs in shared_obs.items():
                if cell not in ag.kb.observations:
                    ag.kb.observations[cell] = obs
                    changed = True
            if not shared_visited <= ag.kb.visited_cells:
                ag.kb.visited_cells |= shared_visited
                changed = True
            if changed:
                self._reinfer(ag)

    @staticmethod
    def _reinfer(ag: KnowledgeBasedAgent) -> None:
        """Reinfere respeitando o modo do agente (estático ou Wumpus móvel)."""
        if ag.tracker is not None:
            ag.inference.update(ag.kb, external_wumpus_prob=ag._anticipatory_belief())
        else:
            ag.inference.update(ag.kb)

    # ------------------------------------------------------------------ #
    # Consultas para a interface
    # ------------------------------------------------------------------ #
    def statuses(self) -> List[AgentStatus]:
        out = []
        for i, (ag, v) in enumerate(zip(self.agents, self.views)):
            out.append(AgentStatus(
                agent_id=i, color=v.color, score=v.score, steps=v.steps,
                arrows=v.arrows, has_gold=v.has_gold, alive=v.alive,
                escaped=v.escaped, finished=ag.finished, intent=ag.intent,
            ))
        return out

    def result_summary(self) -> str:
        """Texto do resultado final (vencedor/equipe)."""
        winners = [i for i, v in enumerate(self.views) if v.escaped and v.has_gold]
        if self.cooperative:
            if winners:
                return f"EQUIPE VENCEU! Agente {winners[0]} trouxe o ouro à saída."
            return "Equipe não conseguiu o ouro."
        if winners:
            return f"Agente {winners[0]} VENCEU a corrida pelo ouro!"
        # ninguém saiu com ouro: vence o maior score
        best = max(range(len(self.views)), key=lambda i: self.views[i].score)
        return f"Ninguém levou o ouro. Maior pontuação: Agente {best} ({self.views[best].score})."
