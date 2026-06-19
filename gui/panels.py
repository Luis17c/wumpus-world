"""Painéis de informação da interface.

Renderizam, em tempo real, o estado interno do agente: posição, percepções,
próxima ação, a Base de Conhecimento completa, o mapa de riscos, as estatísticas
e o log explicável de decisões. O objetivo é tornar o raciocínio do agente
totalmente transparente para a apresentação.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import pygame

from agent import KnowledgeBasedAgent
from environment import World

Color = Tuple[int, int, int]

BG = (28, 30, 40)
PANEL_BG = (38, 41, 54)
HEADER = (90, 170, 255)
TEXT = (220, 224, 235)
MUTED = (150, 156, 172)
GREEN = (80, 210, 130)
YELLOW = (240, 210, 90)
RED = (230, 90, 90)
ORANGE = (240, 150, 70)
BLUE = (90, 150, 240)


def _fmt(cells: List[Tuple[int, int]], limit: int = 8) -> str:
    """Formata uma lista de coordenadas de forma compacta."""
    if not cells:
        return "—"
    shown = ", ".join(f"({x},{y})" for x, y in cells[:limit])
    if len(cells) > limit:
        shown += f"  +{len(cells) - limit}"
    return shown


class SidePanel:
    """Renderiza o painel lateral de informação textual."""

    def __init__(self, rect: pygame.Rect, fonts: dict) -> None:
        self.rect = rect
        self.f_small = fonts["small"]
        self.f_body = fonts["body"]
        self.f_head = fonts["head"]
        self.f_title = fonts["title"]

    def _line(self, surface: pygame.Surface, text: str, x: int, y: int,
              font: pygame.font.Font, color: Color) -> int:
        surface.blit(font.render(text, True, color), (x, y))
        return y + font.get_linesize()

    def _wrap(self, surface: pygame.Surface, text: str, x: int, y: int,
              font: pygame.font.Font, color: Color, max_w: int) -> int:
        words = text.split()
        line = ""
        for w in words:
            test = (line + " " + w).strip()
            if font.size(test)[0] > max_w and line:
                y = self._line(surface, line, x, y, font, color)
                line = w
            else:
                line = test
        if line:
            y = self._line(surface, line, x, y, font, color)
        return y

    def render(self, surface: pygame.Surface, world: World,
               agent: KnowledgeBasedAgent, last_turn) -> None:
        pygame.draw.rect(surface, PANEL_BG, self.rect, border_radius=8)
        x = self.rect.left + 16
        max_w = self.rect.width - 32
        y = self.rect.top + 14
        kb = agent.kb

        y = self._line(surface, "AGENTE — RACIOCÍNIO", x, y, self.f_title, HEADER)
        y += 4

        # Posição e percepções
        percepts = world.current_percepts()
        pnames = ", ".join(p.value for p in percepts) if percepts else "nenhuma"
        y = self._line(surface, f"Posição atual: {world.agent_pos}", x, y, self.f_body, TEXT)
        y = self._line(surface, f"Direção: {world.agent_dir.name}", x, y, self.f_small, MUTED)
        y = self._line(surface, f"Percepções: {pnames}", x, y, self.f_body, YELLOW)
        y += 6

        # Próxima ação / decisão
        y = self._line(surface, "OBJETIVO ATUAL", x, y, self.f_head, HEADER)
        y = self._wrap(surface, agent.intent, x, y, self.f_small, TEXT, max_w)
        y += 4
        y = self._line(surface, "ÚLTIMA DECISÃO", x, y, self.f_head, HEADER)
        if last_turn is not None:
            y = self._wrap(surface, last_turn.justification, x, y, self.f_small, GREEN, max_w)
        y += 8

        # Base de conhecimento
        y = self._line(surface, "BASE DE CONHECIMENTO", x, y, self.f_head, HEADER)
        y = self._line(surface, f"Seguras: {_fmt(sorted(kb.safe_cells))}", x, y, self.f_small, GREEN)
        y = self._line(surface, f"Visitadas: {len(kb.visited_cells)} células", x, y, self.f_small, BLUE)
        y = self._line(surface, f"Fronteira: {_fmt(sorted(kb.frontier_cells))}", x, y, self.f_small, MUTED)
        y = self._line(surface, f"Poço possível: {_fmt(sorted(kb.possible_pits))}", x, y, self.f_small, YELLOW)
        y = self._line(surface, f"Wumpus possível: {_fmt(sorted(kb.possible_wumpus))}", x, y, self.f_small, ORANGE)
        y = self._line(surface, f"Poço CONFIRMADO: {_fmt(sorted(kb.confirmed_pits))}", x, y, self.f_small, RED)
        y = self._line(surface, f"Wumpus CONFIRMADO: {_fmt(sorted(kb.confirmed_wumpus))}", x, y, self.f_small, RED)
        y += 8

        # Mapa de risco (top fronteira)
        y = self._line(surface, "RISCOS (fronteira)", x, y, self.f_head, HEADER)
        ranked = sorted(kb.frontier_cells, key=lambda c: kb.risk_of(c), reverse=True)[:5]
        if not ranked:
            y = self._line(surface, "—", x, y, self.f_small, MUTED)
        for c in ranked:
            pp = kb.pit_prob.get(c, 0.0)
            wp = kb.wumpus_prob.get(c, 0.0)
            txt = f"{c}: poço {pp:.0%} | wumpus {wp:.0%} | risco {kb.risk_of(c):.0%}"
            col = RED if kb.risk_of(c) > 0.6 else (YELLOW if kb.risk_of(c) > 0.25 else GREEN)
            y = self._line(surface, txt, x, y, self.f_small, col)


class StatsBar:
    """Barra inferior com estatísticas e log recente."""

    def __init__(self, rect: pygame.Rect, fonts: dict) -> None:
        self.rect = rect
        self.f_small = fonts["small"]
        self.f_body = fonts["body"]
        self.f_head = fonts["head"]

    def render(self, surface: pygame.Surface, world: World,
               agent: KnowledgeBasedAgent, elapsed: float, status: str) -> None:
        pygame.draw.rect(surface, PANEL_BG, self.rect, border_radius=8)
        kb = agent.kb
        x = self.rect.left + 16
        y = self.rect.top + 10

        inferred = len(kb.possible_pits) + len(kb.possible_wumpus)
        confirmed = len(kb.confirmed_pits) + len(kb.confirmed_wumpus)
        if getattr(world, "moving_wumpus", False):
            alive = sum(1 for _, a in world.wumpuses if a)
            mode = self.f_small.render(
                f"WUMPUS MÓVEL — crença rastreada por filtro Bayesiano | Wumpus vivos: {alive}",
                True, (240, 150, 70))
            surface.blit(mode, (x, y))
            y += self.f_small.get_linesize() + 2
        line1 = (
            f"Passos: {world.steps}   "
            f"Visitadas: {len(kb.visited_cells)}   "
            f"Perigos inferidos: {inferred}   "
            f"Confirmados: {confirmed}   "
            f"Flechas: {world.arrows}   "
            f"Decisões: {len(kb.decision_history)}   "
            f"Tempo: {elapsed:5.1f}s   "
            f"Score: {world.score}"
        )
        surface.blit(self.f_body.render(line1, True, TEXT), (x, y))
        y += self.f_body.get_linesize() + 6

        # status colorido
        col = GREEN if "ouro" in status.lower() or "missão" in status.lower() else (
            RED if "morr" in status.lower() or "devor" in status.lower() else YELLOW)
        surface.blit(self.f_head.render(status, True, col), (x, y))
        y += self.f_head.get_linesize() + 2

        # últimas 2 decisões
        for d in kb.decision_history[-2:]:
            txt = f"[{d.step}] {d.position}->{d.action}: {d.justification}"
            txt = txt if len(txt) < 130 else txt[:127] + "..."
            surface.blit(self.f_small.render(txt, True, MUTED), (x, y))
            y += self.f_small.get_linesize()


class Legend:
    """Pequena legenda de cores sobre o tabuleiro."""

    def __init__(self, fonts: dict) -> None:
        self.f_small = fonts["small"]

    def render(self, surface: pygame.Surface, x: int, y: int) -> None:
        items = [
            ("Visitada", BLUE),
            ("Segura", GREEN),
            ("Risco médio", YELLOW),
            ("Risco alto", RED),
        ]
        for label, color in items:
            pygame.draw.rect(surface, color, (x, y, 14, 14), border_radius=3)
            surface.blit(self.f_small.render(label, True, TEXT), (x + 20, y - 1))
            x += 26 + self.f_small.size(label)[0]
