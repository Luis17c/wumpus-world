"""Janela multiagente (pygame): cooperativo e competitivo.

Mostra todos os agentes coloridos no mesmo tabuleiro, um **placar** lateral com
o status de cada um e o painel de **raciocínio do agente selecionado** (alterna
com TAB). O tabuleiro é colorido segundo a KB do agente selecionado, deixando
visível como aquele agente "enxerga" o mundo. Nenhuma lógica de IA vive aqui.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import pygame

from agent.coordinator import MultiAgentGame

from . import sprites
from .game_window import (C_GRID, C_PATH, C_SAFE, C_UNKNOWN, C_VISITED, _risk_color)
from .panels import BG, PANEL_BG, SidePanel

Coord = Tuple[int, int]

TEXT = (220, 224, 235)
MUTED = (150, 156, 172)
HEADER = (90, 170, 255)
GREEN = (80, 210, 130)
RED = (230, 90, 90)
GOLD = (255, 205, 40)


class MultiGameWindow:
    """Interface gráfica para partidas com múltiplos agentes."""

    def __init__(self, size: int = 6, pit_probability: float = 0.12,
                 num_wumpus: int = 1, num_agents: int = 2, cooperative: bool = True,
                 num_arrows: Optional[int] = None, seed: Optional[int] = None,
                 moving_wumpus: bool = False, wumpus_move_interval: int = 3,
                 wumpus_stay_prob: float = 0.3) -> None:
        pygame.init()
        self.mode_name = "Cooperativo" if cooperative else "Competitivo"
        title = f"Mundo de Wumpus — Multiagente [{self.mode_name}]"
        if moving_wumpus:
            title += " [Wumpus Móvel]"
        pygame.display.set_caption(title)

        self.config = dict(size=size, pit_probability=pit_probability,
                           num_wumpus=num_wumpus, num_agents=max(2, min(4, num_agents)),
                           cooperative=cooperative, num_arrows=num_arrows, seed=seed,
                           moving_wumpus=moving_wumpus,
                           wumpus_move_interval=wumpus_move_interval,
                           wumpus_stay_prob=wumpus_stay_prob)

        # Layout
        self.board_px = 720
        self.panel_w = 470
        self.stats_h = 170
        self.margin = 16
        self.width = self.margin * 3 + self.board_px + self.panel_w
        self.height = self.margin * 3 + self.board_px + self.stats_h
        self.screen = pygame.display.set_mode((self.width, self.height))

        self.fonts = self._load_fonts()
        self.board_rect = pygame.Rect(self.margin, self.margin, self.board_px, self.board_px)
        self.panel_rect = pygame.Rect(self.margin * 2 + self.board_px, self.margin,
                                      self.panel_w, self.board_px + self.stats_h + self.margin)
        self.panel = SidePanel(self.panel_rect, self.fonts)
        self.scoreboard_rect = pygame.Rect(self.margin, self.margin * 2 + self.board_px,
                                           self.board_px, self.stats_h)

        self.selected = 0
        self.auto = False
        self.heatmap = False
        self.reveal = False
        self.step_delay = 0.35
        self.clock = pygame.time.Clock()
        self.reset(seed=seed)

    # ------------------------------------------------------------------ #
    def _load_fonts(self) -> Dict[str, pygame.font.Font]:
        def mk(sz: int, bold: bool = False) -> pygame.font.Font:
            return pygame.font.SysFont("consolas,dejavusansmono,monospace", sz, bold=bold)
        cell_px = self.board_px // max(4, self.config["size"])
        return {
            "small": mk(15), "body": mk(17), "head": mk(18, True),
            "title": mk(21, True), "cell": mk(13), "big": mk(40, True),
            "marker": mk(max(16, int(cell_px * 0.30)), True),
        }

    def reset(self, seed: Optional[int] = None) -> None:
        cfg = dict(self.config)
        cfg["seed"] = seed
        self.game = MultiAgentGame(
            size=cfg["size"], pit_probability=cfg["pit_probability"],
            num_wumpus=cfg["num_wumpus"], num_agents=cfg["num_agents"],
            cooperative=cfg["cooperative"], num_arrows=cfg["num_arrows"], seed=cfg["seed"],
            moving_wumpus=cfg["moving_wumpus"], wumpus_move_interval=cfg["wumpus_move_interval"],
            wumpus_stay_prob=cfg["wumpus_stay_prob"])
        self.status = f"Pronto ({self.mode_name}). ESPAÇO = passo, A = auto, TAB = trocar agente."
        self.start_time = time.time()
        self.elapsed = 0.0
        self.finished = False
        self._last_step_time = 0.0

    # ------------------------------------------------------------------ #
    def sel_view(self):
        return self.game.views[self.selected]

    def sel_agent(self):
        return self.game.agents[self.selected]

    # ------------------------------------------------------------------ #
    def run(self) -> None:
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    running = self._handle_key(event.key)
            if self.auto and not self.finished:
                now = time.time()
                if now - self._last_step_time >= self.step_delay:
                    self._do_step()
                    self._last_step_time = now
            if not self.finished:
                self.elapsed = time.time() - self.start_time
            self._draw()
            self.clock.tick(60)
        pygame.quit()

    def _handle_key(self, key: int) -> bool:
        n = len(self.game.agents)
        if key in (pygame.K_ESCAPE, pygame.K_q):
            return False
        if key == pygame.K_SPACE:
            self._do_step()
        elif key == pygame.K_a:
            self.auto = not self.auto
            self._last_step_time = 0.0
        elif key == pygame.K_TAB:
            self.selected = (self.selected + 1) % n
        elif key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
            idx = key - pygame.K_1
            if idx < n:
                self.selected = idx
        elif key == pygame.K_h:
            self.heatmap = not self.heatmap
        elif key == pygame.K_t:
            self.reveal = not self.reveal
        elif key == pygame.K_r:
            self.reset(seed=None)
        elif key == pygame.K_n:
            self.reset(seed=self.config["seed"])
        elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.step_delay = max(0.05, self.step_delay - 0.07)
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.step_delay = min(2.0, self.step_delay + 0.07)
        return True

    def _do_step(self) -> None:
        if self.finished:
            return
        res = self.game.step_once()
        if res is not None:
            i, turn = res
            self.status = f"Agente {i}: {turn.message}"
            # acompanha automaticamente o agente que acabou de agir
            self.selected = i
        if self.game.finished:
            self.finished = True
            self.auto = False
            self.reveal = True
            self.status = self.game.result_summary()

    # ------------------------------------------------------------------ #
    # Renderização
    # ------------------------------------------------------------------ #
    def _cell_rect(self, x: int, y: int) -> pygame.Rect:
        n = self.config["size"]
        cs = self.board_px // n
        px = self.board_rect.left + x * cs
        py = self.board_rect.top + (n - 1 - y) * cs
        return pygame.Rect(px, py, cs, cs)

    def _draw(self) -> None:
        self.screen.fill(BG)
        self._draw_board()
        # painel do agente selecionado, com borda na cor do agente
        self.panel.render(self.screen, self.sel_view(), self.sel_agent(),
                          self.game.last_turns[self.selected])
        pygame.draw.rect(self.screen, self.sel_view().color, self.panel_rect, 3, border_radius=8)
        self._draw_scoreboard()
        self._draw_hint()
        pygame.display.flip()

    def _draw_board(self) -> None:
        kb = self.sel_agent().kb
        n = self.config["size"]
        cell_font = self.fonts["cell"]
        for x in range(n):
            for y in range(n):
                rect = self._cell_rect(x, y)
                color = self._cell_color((x, y), kb)
                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, C_GRID, rect, 1)
                lbl = cell_font.render(f"{x},{y}", True, (210, 214, 226))
                self.screen.blit(lbl, (rect.left + 3, rect.bottom - lbl.get_height() - 2))
                self._draw_cell_contents((x, y), rect, kb)
        self._draw_wumpus_belief()
        self._draw_plan()
        self._draw_agents()

    def _draw_wumpus_belief(self) -> None:
        """Marca com '?' as células de maior crença do agente selecionado (móvel)."""
        if not self.game.shared.moving_wumpus or self.reveal:
            return
        kb = self.sel_agent().kb
        living = sum(1 for _, a in self.game.shared.wumpuses if a)
        if living <= 0:
            return
        visited = self.sel_view().agent_pos
        items = [(c, b) for c, b in kb.wumpus_prob.items()
                 if b > 1e-4 and c != visited and c not in kb.visited_cells]
        if not items:
            return
        items.sort(key=lambda t: t[1], reverse=True)
        top = items[0][1]
        shown = [(c, b) for i, (c, b) in enumerate(items) if i < living or b >= 0.08]
        for c, b in shown:
            rect = self._cell_rect(*c)
            ratio = min(1.0, b / max(top, 1e-9))
            radius = int(min(rect.width, rect.height) * (0.14 + 0.20 * ratio))
            overlay = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
            overlay_color = (255, 120, 30, int(70 + 150 * ratio))
            pygame.draw.circle(overlay, overlay_color, (rect.width // 2, rect.height // 2), radius)
            self.screen.blit(overlay, rect.topleft)
            q = self.fonts["marker"].render("?", True, (25, 15, 5))
            self.screen.blit(q, (rect.centerx - q.get_width() // 2,
                                 rect.centery - q.get_height() // 2))

    def _cell_color(self, pos: Coord, kb) -> Tuple[int, int, int]:
        if pos in kb.visited_cells:
            return C_VISITED
        if pos in kb.safe_cells:
            return C_SAFE
        if pos in kb.frontier_cells and self.heatmap:
            return _risk_color(kb.risk_of(pos))
        return C_UNKNOWN

    def _draw_cell_contents(self, pos: Coord, rect: pygame.Rect, kb) -> None:
        shared = self.game.shared
        cell = shared.grid[pos]
        if pos in kb.visited_cells:
            obs = kb.observations.get(pos)
            if obs:
                if obs.breeze:
                    sprites.draw_breeze(self.screen, rect)
                if obs.stench:
                    sprites.draw_stench(self.screen, rect)
        if self.reveal:
            if cell.pit:
                sprites.draw_pit(self.screen, rect)
            if cell.wumpus:
                sprites.draw_wumpus(self.screen, rect, alive=shared.wumpus_alive.get(pos, False))
            if pos == shared.gold_pos and not shared.gold_taken:
                sprites.draw_gold(self.screen, rect)
        else:
            if pos in kb.confirmed_pits:
                sprites.draw_pit(self.screen, rect)
            elif pos in kb.confirmed_wumpus:
                sprites.draw_wumpus(self.screen, rect, alive=True)
            if cell.gold and not shared.gold_taken and pos in kb.visited_cells:
                sprites.draw_gold(self.screen, rect)

    def _draw_plan(self) -> None:
        ag = self.sel_agent()
        plan = ag.plan
        if not plan:
            return
        prev = self.sel_view().agent_pos
        for c in plan:
            r1 = self._cell_rect(*prev)
            r2 = self._cell_rect(*c)
            pygame.draw.line(self.screen, self.sel_view().color, r1.center, r2.center, 3)
            prev = c

    def _draw_agents(self) -> None:
        # agrupa por célula para deslocar agentes sobrepostos
        by_cell: Dict[Coord, List[int]] = {}
        for v in self.game.views:
            if v.alive and not v.escaped:
                by_cell.setdefault(v.agent_pos, []).append(v.id)
        for pos, ids in by_cell.items():
            base = self._cell_rect(*pos)
            k = len(ids)
            for slot, aid in enumerate(ids):
                v = self.game.views[aid]
                if k == 1:
                    sub = base.inflate(-base.width // 3, -base.height // 3)
                else:
                    sw, sh = base.width // 2, base.height // 2
                    ox = (slot % 2) * sw
                    oy = (slot // 2) * sh
                    sub = pygame.Rect(base.left + ox, base.top + oy, sw, sh)
                sprites.draw_agent(self.screen, sub, v.agent_dir.vector, v.has_gold, v.color)
                tag = self.fonts["marker"].render(str(aid), True, (255, 255, 255))
                self.screen.blit(tag, (sub.centerx - tag.get_width() // 2,
                                       sub.top - 2))

    # ------------------------------------------------------------------ #
    def _draw_scoreboard(self) -> None:
        rect = self.scoreboard_rect
        pygame.draw.rect(self.screen, PANEL_BG, rect, border_radius=8)
        x = rect.left + 14
        y = rect.top + 8
        extra = ""
        if self.game.shared.moving_wumpus:
            alive = sum(1 for _, a in self.game.shared.wumpuses if a)
            extra = f"   |   Wumpus móvel (vivos: {alive})"
        title = (f"PLACAR — {self.mode_name.upper()}   |   Rodada {self.game.rounds}"
                 f"   |   Tempo {self.elapsed:4.1f}s{extra}")
        self.screen.blit(self.fonts["head"].render(title, True, HEADER), (x, y))
        y += self.fonts["head"].get_linesize() + 4

        for st in self.game.statuses():
            row_h = self.fonts["body"].get_linesize() + 2
            if st.agent_id == self.selected:
                pygame.draw.rect(self.screen, (60, 64, 84),
                                 (x - 6, y - 1, rect.width - 16, row_h), border_radius=4)
            pygame.draw.rect(self.screen, st.color, (x, y + 2, 14, 14), border_radius=3)
            col = RED if not st.alive else (GREEN if (st.escaped and st.has_gold) else TEXT)
            line = (f"Agente {st.agent_id}  {st.label:<13} "
                    f"score {st.score:5d}  passos {st.steps:3d}  flechas {st.arrows}"
                    f"  {'[OURO]' if st.has_gold else ''}")
            self.screen.blit(self.fonts["body"].render(line, True, col), (x + 22, y))
            y += row_h

        # status / resultado
        y += 2
        col = GREEN if ("venceu" in self.status.lower() or "ouro" in self.status.lower()) else (
            RED if ("morto" in self.status.lower() or "devor" in self.status.lower()) else MUTED)
        msg = self.status if len(self.status) < 96 else self.status[:93] + "..."
        self.screen.blit(self.fonts["small"].render(msg, True, col), (x, y))

    def _draw_hint(self) -> None:
        hint = ("ESPAÇO: passo   A: auto   TAB/1-4: agente   +/-: vel   "
                "H: heatmap   T: revelar   R: novo   N: replay   Q: sair")
        surf = self.fonts["small"].render(hint, True, MUTED)
        self.screen.blit(surf, (self.margin, self.height - 18))
