"""Janela principal do jogo (pygame).

Orquestra ambiente, agente e renderização. Não contém lógica de IA — apenas
consome o estado do agente/KB e o desenha. Suporta execução passo a passo,
modo automático, heatmap de risco, revelação do mundo e replay determinístico.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import pygame

from agent import KnowledgeBasedAgent
from environment import Direction, World

from . import sprites
from .panels import BG, SidePanel, StatsBar, Legend

Coord = Tuple[int, int]

# Cores de fundo das células conforme o conhecimento.
C_UNKNOWN = (60, 64, 80)
C_VISITED = (52, 92, 150)
C_SAFE = (46, 120, 84)
C_GRID = (30, 32, 42)
C_PATH = (255, 235, 120)
C_TARGET = (255, 255, 255)


def _risk_color(risk: float) -> Tuple[int, int, int]:
    """Interpola verde→amarelo→vermelho conforme o risco [0,1].

    A transição é "honesta": só riscos bem baixos ficam verdes. A partir de ~20%
    a célula já puxa para o amarelo e, perto de 40%, para o laranja/vermelho —
    assim uma célula arriscada não parece segura no heatmap.
    """
    risk = max(0.0, min(1.0, risk))
    if risk < 0.20:
        # verde (seguro) -> amarelo
        t = risk / 0.20
        return (int(70 + t * 170), 200, int(120 - t * 30))
    if risk < 0.45:
        # amarelo -> vermelho
        t = (risk - 0.20) / 0.25
        return (240, int(200 - t * 150), int(90 - t * 35))
    return (230, 50, 50)  # risco alto: vermelho forte


class GameWindow:
    """Aplicação gráfica completa do Mundo de Wumpus."""

    def __init__(self, size: int = 6, pit_probability: float = 0.18,
                 num_wumpus: int = 1, num_arrows: Optional[int] = None,
                 seed: Optional[int] = None, moving_wumpus: bool = False,
                 wumpus_move_interval: int = 3, wumpus_stay_prob: float = 0.5) -> None:
        pygame.init()
        title = "Mundo de Wumpus — Agente Baseado em Conhecimento"
        if moving_wumpus:
            title += " [Wumpus Móvel]"
        pygame.display.set_caption(title)

        self.config = dict(size=size, pit_probability=pit_probability,
                           num_wumpus=num_wumpus, num_arrows=num_arrows, seed=seed,
                           moving_wumpus=moving_wumpus,
                           wumpus_move_interval=wumpus_move_interval,
                           wumpus_stay_prob=wumpus_stay_prob)

        # Layout
        self.board_px = 720
        self.panel_w = 470
        self.stats_h = 120
        self.margin = 16
        self.width = self.margin * 3 + self.board_px + self.panel_w
        self.height = self.margin * 3 + self.board_px + self.stats_h
        self.screen = pygame.display.set_mode((self.width, self.height))

        self.fonts = self._load_fonts()
        board_rect = pygame.Rect(self.margin, self.margin, self.board_px, self.board_px)
        self.board_rect = board_rect
        self.panel = SidePanel(
            pygame.Rect(self.margin * 2 + self.board_px, self.margin,
                        self.panel_w, self.board_px + self.stats_h + self.margin),
            self.fonts,
        )
        self.stats = StatsBar(
            pygame.Rect(self.margin, self.margin * 2 + self.board_px,
                        self.board_px, self.stats_h),
            self.fonts,
        )
        self.legend = Legend(self.fonts)

        # Estado de interface
        self.auto = False
        self.heatmap = False
        self.reveal = False
        self.step_delay = 0.45  # segundos entre passos no modo auto
        self.clock = pygame.time.Clock()

        self.reset(seed=seed)

    # ------------------------------------------------------------------ #
    def _load_fonts(self) -> Dict[str, pygame.font.Font]:
        def mk(sz: int, bold: bool = False) -> pygame.font.Font:
            return pygame.font.SysFont("consolas,dejavusansmono,monospace", sz, bold=bold)
        cell_px = self.board_px // max(4, self.config["size"])
        return {
            "small": mk(15),
            "body": mk(17),
            "head": mk(18, True),
            "title": mk(21, True),
            "cell": mk(13),
            "big": mk(40, True),
            "marker": mk(max(20, int(cell_px * 0.42)), True),
        }

    def reset(self, seed: Optional[int] = None) -> None:
        """(Re)inicia o mundo e o agente."""
        cfg = dict(self.config)
        cfg["seed"] = seed
        self.world = World(size=cfg["size"], pit_probability=cfg["pit_probability"],
                           num_wumpus=cfg["num_wumpus"], num_arrows=cfg["num_arrows"],
                           seed=cfg["seed"], moving_wumpus=cfg["moving_wumpus"],
                           wumpus_move_interval=cfg["wumpus_move_interval"],
                           wumpus_stay_prob=cfg["wumpus_stay_prob"])
        self.initial_arrows = self.world.arrows
        self.agent = KnowledgeBasedAgent(self.world, pit_prior=cfg["pit_probability"])
        self.last_turn = None
        self.status = "Pronto. ESPAÇO = passo, A = automático."
        self.start_time = time.time()
        self.elapsed = 0.0
        self.finished = False
        self._last_step_time = 0.0

    # ------------------------------------------------------------------ #
    # Loop principal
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
        if key in (pygame.K_ESCAPE, pygame.K_q):
            return False
        if key == pygame.K_SPACE:
            self._do_step()
        elif key == pygame.K_a:
            self.auto = not self.auto
            self._last_step_time = 0.0
        elif key == pygame.K_h:
            self.heatmap = not self.heatmap
        elif key == pygame.K_t:
            self.reveal = not self.reveal
        elif key == pygame.K_r:
            self.reset(seed=None)  # novo mundo aleatório
        elif key == pygame.K_n:
            self.reset(seed=self.config["seed"])  # mesmo mundo (replay)
        elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.step_delay = max(0.05, self.step_delay - 0.1)
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.step_delay = min(2.0, self.step_delay + 0.1)
        return True

    def _do_step(self) -> None:
        if self.finished:
            return
        turn = self.agent.step()
        self.last_turn = turn
        self.status = turn.message
        if turn.done:
            self.finished = True
            self.auto = False
            if turn.won:
                self.status = "MISSÃO CUMPRIDA: ouro coletado e saída segura! " + turn.message
            elif turn.dead:
                self.status = "FIM: " + turn.message
                self.reveal = True
            else:
                self.status = "ENCERRADO: " + turn.message

    # ------------------------------------------------------------------ #
    # Renderização
    # ------------------------------------------------------------------ #
    def _cell_rect(self, x: int, y: int) -> pygame.Rect:
        n = self.world.size
        cs = self.board_px // n
        # origem (0,0) no canto inferior esquerdo
        px = self.board_rect.left + x * cs
        py = self.board_rect.top + (n - 1 - y) * cs
        return pygame.Rect(px, py, cs, cs)

    def _draw(self) -> None:
        self.screen.fill(BG)
        self._draw_board()
        self.panel.render(self.screen, self.world, self.agent, self.last_turn)
        self.stats.render(self.screen, self.world, self.agent, self.elapsed, self.status)
        self._draw_controls_hint()
        pygame.display.flip()

    def _draw_board(self) -> None:
        kb = self.agent.kb
        n = self.world.size
        cs = self.board_px // n
        cell_font = self.fonts["cell"]

        for x in range(n):
            for y in range(n):
                rect = self._cell_rect(x, y)
                pos = (x, y)
                color = self._cell_color(pos)
                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, C_GRID, rect, 1)

                # rótulo de coordenada
                lbl = cell_font.render(f"{x},{y}", True, (210, 214, 226))
                self.screen.blit(lbl, (rect.left + 3, rect.bottom - lbl.get_height() - 2))

                self._draw_cell_contents(pos, rect)

        # marcadores de crença do Wumpus (modo móvel)
        self._draw_wumpus_belief()
        # caminho planejado
        self._draw_plan()
        # legenda
        self.legend.render(self.screen, self.board_rect.left + 2,
                           self.board_rect.bottom + 0)

        if self.finished:
            self._draw_end_banner()

    def _cell_color(self, pos: Coord) -> Tuple[int, int, int]:
        kb = self.agent.kb
        if pos == self.world.agent_pos:
            return (70, 110, 175)
        if pos in kb.visited_cells:
            return C_VISITED
        if pos in kb.safe_cells:
            return C_SAFE
        # No modo de Wumpus móvel a crença se espalha por todo o tabuleiro, não
        # só pela fronteira: colorimos qualquer célula não visitada pelo risco
        # (poço + crença de Wumpus), para a "nuvem" de crença ser visível e
        # acompanhar o Wumpus pela caverna.
        if self.world.moving_wumpus:
            if self.heatmap:
                return _risk_color(kb.risk_of(pos))
            return C_UNKNOWN
        if pos in kb.frontier_cells:
            if self.heatmap:
                return _risk_color(kb.risk_of(pos))
            return C_UNKNOWN
        return C_UNKNOWN

    def _draw_cell_contents(self, pos: Coord, rect: pygame.Rect) -> None:
        world = self.world
        kb = self.agent.kb
        cell = world.grid[pos]

        # Percepções nas células visitadas
        if pos in kb.visited_cells:
            obs = kb.observations.get(pos)
            if obs:
                if obs.breeze:
                    sprites.draw_breeze(self.screen, rect)
                if obs.stench:
                    sprites.draw_stench(self.screen, rect)

        # Revelação (game over ou modo debug): mostra a verdade do mundo
        if self.reveal:
            if cell.pit:
                sprites.draw_pit(self.screen, rect)
            if cell.wumpus:
                sprites.draw_wumpus(self.screen, rect, alive=world.wumpus_alive.get(pos, False))
            if cell.gold:
                sprites.draw_gold(self.screen, rect)
        else:
            # ícones de inferência (sem trapacear)
            if pos in kb.confirmed_pits:
                sprites.draw_pit(self.screen, rect)
            elif pos in kb.confirmed_wumpus:
                sprites.draw_wumpus(self.screen, rect, alive=True)
            if cell.gold and pos in kb.visited_cells and not world.has_gold:
                sprites.draw_gold(self.screen, rect)

        # Ouro coletado: mostra marca onde estava? (apenas se visitado)
        # Agente por cima de tudo
        if pos == world.agent_pos:
            sprites.draw_agent(self.screen, rect, world.agent_dir.vector, world.has_gold)

    def _draw_wumpus_belief(self) -> None:
        """Marca com '?' as células de maior crença de localização do Wumpus.

        Só no modo móvel e enquanto o mundo não está revelado. O tamanho, a
        opacidade e o percentual escalam com a crença do filtro Bayesiano,
        tornando visível "onde o agente acha que o Wumpus está".
        """
        if not self.world.moving_wumpus or self.reveal:
            return
        kb = self.agent.kb
        living = sum(1 for _, a in self.world.wumpuses if a)
        if living <= 0:
            return
        items = [
            (c, b) for c, b in kb.wumpus_prob.items()
            if b > 1e-4 and c != self.world.agent_pos and c not in kb.visited_cells
        ]
        if not items:
            return
        items.sort(key=lambda t: t[1], reverse=True)
        top = items[0][1]
        # Sempre mostra as N células mais prováveis (N = Wumpus vivos), além de
        # quaisquer outras com crença relevante — assim o "?" aparece desde o
        # início, mesmo com a crença ainda difusa.
        primary = {c for c, _ in items[:living]}
        shown = [(c, b) for i, (c, b) in enumerate(items) if i < living or b >= 0.08]

        for c, b in shown:
            rect = self._cell_rect(*c)
            ratio = min(1.0, b / max(top, 1e-9))
            radius = int(min(rect.width, rect.height) * (0.16 + 0.22 * ratio))
            overlay = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
            alpha = int(70 + 150 * ratio)
            if c in primary:
                color = (255, 120, 30, alpha)
            else:
                color = (255, 180, 90, max(45, alpha // 2))
            pygame.draw.circle(overlay, color, (rect.width // 2, rect.height // 2), radius)
            self.screen.blit(overlay, rect.topleft)

            q = self.fonts["marker"].render("?", True, (25, 15, 5))
            self.screen.blit(q, (rect.centerx - q.get_width() // 2,
                                 rect.centery - q.get_height() // 2 - 4))
            pct = self.fonts["small"].render(f"{b:.0%}", True, (30, 18, 6))
            self.screen.blit(pct, (rect.centerx - pct.get_width() // 2,
                                   rect.centery + q.get_height() // 2 - 6))

    def _draw_plan(self) -> None:
        plan = self.agent.plan
        if not plan:
            return
        prev = self.world.agent_pos
        for c in plan:
            r1 = self._cell_rect(*prev)
            r2 = self._cell_rect(*c)
            pygame.draw.line(self.screen, C_PATH, r1.center, r2.center, 3)
            pygame.draw.circle(self.screen, C_PATH, r2.center, 4)
            prev = c

    def _draw_end_banner(self) -> None:
        won = self.last_turn and self.last_turn.won
        dead = self.last_turn and self.last_turn.dead
        text = "VITÓRIA!" if won else ("DERROTA" if dead else "FIM")
        color = (90, 220, 140) if won else ((230, 90, 90) if dead else (240, 210, 90))
        surf = self.fonts["big"].render(text, True, color)
        bg = pygame.Surface((surf.get_width() + 40, surf.get_height() + 20), pygame.SRCALPHA)
        bg.fill((0, 0, 0, 160))
        cx = self.board_rect.centerx
        cy = self.board_rect.centery
        self.screen.blit(bg, (cx - bg.get_width() // 2, cy - bg.get_height() // 2))
        self.screen.blit(surf, (cx - surf.get_width() // 2, cy - surf.get_height() // 2))

    def _draw_controls_hint(self) -> None:
        hint = ("ESPAÇO: passo   A: auto   +/-: velocidade   H: heatmap   "
                "T: revelar   R: novo mundo   N: replay   Q: sair")
        surf = self.fonts["small"].render(hint, True, (150, 156, 172))
        self.screen.blit(surf, (self.margin, self.height - 18))
