"""O agente baseado em conhecimento (Knowledge-Based Agent).

Implementa o ciclo clássico *perceber → atualizar conhecimento → inferir →
planejar → agir*. Cada decisão é justificada em linguagem natural e registrada
no histórico, de modo que nunca há movimentos aleatórios: toda ação tem uma
razão fundamentada na KB.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from environment.world import Direction, Percept, World
from .inference import InferenceEngine
from .knowledge_base import KnowledgeBase, Observation
from .planner import Planner
from .tracker import WumpusTracker

Coord = Tuple[int, int]


@dataclass
class AgentTurn:
    """Resumo de um turno do agente, consumido pela interface."""

    action: str
    message: str
    justification: str
    done: bool = False
    won: bool = False
    dead: bool = False


class KnowledgeBasedAgent:
    """Agente autônomo que raciocina sobre o Mundo de Wumpus."""

    def __init__(self, world: World, pit_prior: float = 0.18) -> None:
        """Inicializa o agente e percebe a célula inicial.

        Args:
            world: Ambiente já gerado.
            pit_prior: Probabilidade a priori de poço (informa a inferência).
        """
        self.world = world
        self.kb = KnowledgeBase(world.size)
        self.inference = InferenceEngine(pit_prior, world.num_wumpus)
        self.planner = Planner(world.size)

        self.plan: List[Coord] = []          # próximas células a caminhar
        self.intent: str = "Explorar o mundo em busca do ouro."
        self.pending_shot: Optional[Tuple[Coord, Direction]] = None
        self.finished: bool = False
        self.victory: bool = False

        # Modo de Wumpus móvel: usa um filtro Bayesiano para rastrear a posição.
        self.moving = world.moving_wumpus
        self.tracker: Optional[WumpusTracker] = None
        if self.moving:
            self.inference.dynamic_wumpus = True
            self.tracker = WumpusTracker(
                world.size, world.num_wumpus, stay_prob=world.wumpus_stay_prob
            )

        self._perceive_and_infer()

    # ================================================================== #
    # Percepção
    # ================================================================== #
    def _perceive_and_infer(self) -> None:
        """Registra percepções da célula atual e roda a inferência."""
        percepts = self.world.current_percepts()
        obs = Observation(
            breeze=Percept.BREEZE in percepts,
            stench=Percept.STENCH in percepts,
            glitter=Percept.GLITTER in percepts,
        )
        self.kb.record_visit(self.world.agent_pos, obs)
        if self.moving and self.tracker is not None:
            # Correção do filtro com a evidência de cheiro atual.
            self.tracker.observe(self.world.agent_pos, obs.stench, self.kb.confirmed_pits)
            self.inference.update(self.kb, external_wumpus_prob=self._anticipatory_belief())
            # Com o Wumpus em movimento, planos ficam obsoletos: replaneja sempre.
            self.plan = []
        else:
            self.inference.update(self.kb)

    def _anticipatory_belief(self) -> dict:
        """Crença usada para decisões: máximo entre o agora e a predição de 1 passo.

        Uma célula é tratada como perigosa se o Wumpus está nela agora OU pode se
        mover para ela no próximo turno — evita ser emboscado ao entrar numa
        célula para a qual o Wumpus se desloca em seguida.
        """
        assert self.tracker is not None
        now = self.tracker.belief
        nxt = self.tracker.lookahead(self.kb.confirmed_pits)
        return {c: max(now.get(c, 0.0), nxt.get(c, 0.0)) for c in now}

    def _note_dead_wumpus_from_scream(self) -> None:
        """Após um grito, marca como mortos os wumpus consistentes com o tiro."""
        # Não sabemos a posição exata; o ambiente atualiza o cheiro. Registramos
        # mortes confirmadas: qualquer wumpus confirmado que agora não gera mais
        # cheiro coerente. Abordagem prática: marcamos o alvo do tiro pendente.
        pass

    # ================================================================== #
    # Ciclo de decisão
    # ================================================================== #
    def step(self) -> AgentTurn:
        """Executa um turno do agente e, em seguida, avança o mundo.

        No modo de Wumpus móvel, após a ação do agente o ambiente avança seu
        relógio (os Wumpus podem se mover), e o filtro Bayesiano executa o passo
        de predição seguido de uma nova correção.
        """
        turn = self._decide_and_act()
        if self.moving and not self.finished and self.world.alive and not turn.done:
            dead = self._world_tick()
            if dead is not None:
                return dead
        return turn

    def _world_tick(self) -> Optional[AgentTurn]:
        """Avança o mundo (movimento do Wumpus) e atualiza o filtro."""
        ev = self.world.advance()
        if ev["killed_agent"]:
            self.finished = True
            self.intent = "Um Wumpus alcançou o agente."
            return AgentTurn("eaten",
                             "Um Wumpus se moveu até a célula do agente e o devorou!",
                             self.intent, done=True, dead=True)
        if ev["moved"] and self.tracker is not None:
            self.tracker.predict(self.kb.confirmed_pits)  # passo de predição
            cur = self.world.agent_pos
            percepts = self.world.current_percepts()
            stench = Percept.STENCH in percepts
            # Re-grava a percepção da célula atual: após o Wumpus se mover, o
            # cheiro aqui pode ter mudado — a interface deve refletir isso.
            self.kb.observations[cur] = Observation(
                breeze=Percept.BREEZE in percepts,
                stench=stench,
                glitter=Percept.GLITTER in percepts,
            )
            self.tracker.observe(cur, stench, self.kb.confirmed_pits)
            self.inference.update(self.kb, external_wumpus_prob=self._anticipatory_belief())
            self.plan = []
        return None

    def notify_world_advanced(self, moved: bool) -> None:
        """Reage ao relógio global do mundo (usado no modo multiagente).

        Em partidas multiagente o movimento do Wumpus é dirigido pelo coordenador
        (relógio único), não pelo ``_world_tick`` interno. Este método executa a
        predição/correção do filtro para o agente após o mundo avançar.
        """
        if self.tracker is None or self.finished or not self.world.alive:
            return
        if moved:
            self.tracker.predict(self.kb.confirmed_pits)
        cur = self.world.agent_pos
        percepts = self.world.current_percepts()
        stench = Percept.STENCH in percepts
        self.kb.observations[cur] = Observation(
            breeze=Percept.BREEZE in percepts,
            stench=stench,
            glitter=Percept.GLITTER in percepts,
        )
        self.tracker.observe(cur, stench, self.kb.confirmed_pits)
        self.inference.update(self.kb, external_wumpus_prob=self._anticipatory_belief())
        self.plan = []

    def _decide_and_act(self) -> AgentTurn:
        """Raciocínio e ação do agente (um turno do ponto de vista do agente)."""
        if self.finished:
            return AgentTurn("none", "Execução encerrada.", self.intent, done=True,
                             won=self.victory, dead=not self.world.alive)
        if not self.world.alive:
            self.finished = True
            return AgentTurn("dead", "O agente morreu.", self.intent, done=True, dead=True)
        if self.world.escaped:
            self.finished = True
            return AgentTurn("escaped", "O agente já saiu.", self.intent, done=True,
                             won=self.world.has_gold)

        pos = self.world.agent_pos
        step_no = self.world.steps

        # ============================================================== #
        # ORDEM DE PRIORIDADE DAS DECISÕES (do mais importante p/ o último)
        # O agente NUNCA anda no aleatório: ele desce essa lista e faz a primeira
        # coisa que se aplica. Toda escolha vira um texto de justificativa.
        #   1) Tem brilho? Pega o ouro (é o objetivo, vale +1000).
        #   1.5) (Wumpus móvel) Crença alta numa direção? Atira a flecha.
        #   2) Já tenho o ouro? Volto pra (0,0) e saio.
        #   3) Tenho um tiro planejado e estou alinhado? Atiro.
        #   4) Tenho um caminho seguro já planejado? Sigo o próximo passo.
        #   5) Escolho a célula SEGURA mais perto ainda não visitada (via A*).
        #   6) Sem célula segura? Tento usar a flecha p/ abrir caminho.
        #   7) Ainda travado? Arrisco a célula de MENOR risco (dentro de um limite).
        #   8) Sem nenhuma opção boa? Volto pra (0,0) e saio (preservo a pontuação).
        # ============================================================== #

        # 1) Pegar ouro se houver brilho.
        if not self.world.has_gold and Percept.GLITTER in self.world.current_percepts():
            res = self.world.grab()
            why = "Brilho detectado na célula atual: pegar o ouro é a ação ótima (+1000)."
            self.intent = "Ouro coletado! Planejar retorno seguro a (0,0)."
            self.kb.gold_grabbed = True
            self.kb.log_decision(step_no, pos, "grab", pos, why)
            self.plan = []  # forçar replanejamento para casa
            return AgentTurn("grab", res.message, why)

        # 1.5) Tiro oportunista (modo móvel): se a crença do filtro aponta um
        # Wumpus provável numa direção, dispara proativamente — eliminá-lo torna
        # o resto da exploração muito mais segura. Se errar, a flecha vira sensor.
        if self.moving and not self.world.has_gold:
            shot = self._opportunistic_shot(pos, step_no)
            if shot is not None:
                return shot

        # 2) Com o ouro: retornar e sair.
        if self.world.has_gold:
            return self._return_home(pos, step_no)

        # 3) Executar tiro pendente, se alinhado.
        if self.pending_shot is not None:
            target, direction = self.pending_shot
            if self._aligned(pos, target, direction):
                self.pending_shot = None
                res = self.world.shoot(direction)
                why = (
                    f"Disparando flecha para {direction.name} mirando o Wumpus "
                    f"provável em {target} para abrir caminho seguro."
                )
                self.kb.log_decision(step_no, pos, "shoot", target, why)
                if res.scream:
                    # Um wumpus morreu na linha do tiro.
                    self.kb.wumpus_killed += 1
                    if self.moving and self.tracker is not None:
                        self.tracker.on_kill()
                        self.inference.update(self.kb, external_wumpus_prob=self.tracker.belief)
                    else:
                        # Estático: só atribuímos a morte ao alvo se o raio
                        # estava comprovadamente limpo (sem suspeito mais perto).
                        if self._ray_clear_to(pos, target, direction):
                            self.kb.dead_wumpus.add(target)
                        self.inference.update(self.kb)
                self.intent = "Wumpus eliminado — reavaliando rotas." if res.scream else self.intent
                return AgentTurn("shoot", res.message, why)

        # 4) Seguir plano de exploração em andamento.
        if self.plan:
            return self._follow_plan(pos, step_no, "Explorando rota segura planejada.")

        # 5) Escolher nova célula segura para explorar.
        choice = self.planner.choose_exploration_target(self.kb, pos)
        if choice is not None:
            target, path, why = choice
            self.plan = path[1:]
            self.intent = f"Explorar célula segura {target}."
            self.kb.log_decision(step_no, pos, "plan_explore", target, why)
            return self._follow_plan(pos, step_no, why)

        # 6) Sem células seguras: tentar usar flecha para desbloquear.
        shot = self._plan_shot(pos)
        if shot is not None:
            return self._follow_plan(pos, step_no, self.intent)

        # 7) Assumir risco calculado, dentro do orçamento. Com Wumpus móvel,
        # apostar é evitado: a crença muda a cada turno e emboscadas tornam
        # gambles caros — preferimos preservar a pontuação.
        risky = None if self.moving else self.planner.choose_risky_target(self.kb, pos)
        if risky is not None:
            target, path, why = risky
            self.plan = path[1:]
            self.intent = f"Risco calculado rumo a {target}."
            self.kb.log_decision(step_no, pos, "plan_risky", target, why)
            return self._follow_plan(pos, step_no, why)

        # 8) Sem opções seguras nem aceitáveis: voltar e sair sem o ouro.
        return self._give_up(pos, step_no)

    # ------------------------------------------------------------------ #
    # Sub-rotinas de ação
    # ------------------------------------------------------------------ #
    def _follow_plan(self, pos: Coord, step_no: int, why: str) -> AgentTurn:
        """Dá o próximo passo do plano atual."""
        if not self.plan:
            return AgentTurn("wait", "Sem passos planejados.", why)
        nxt = self.plan.pop(0)
        res = self.world.move_to(nxt)
        if not self.world.alive:
            # Não registramos a célula letal como visitada/segura: o agente
            # morreu ao entrar nela (foi uma aposta de risco consciente).
            self.finished = True
            return AgentTurn("move", res.message, why, done=True, dead=True)
        self._perceive_and_infer()
        return AgentTurn("move", res.message, why)

    def _return_home(self, pos: Coord, step_no: int) -> AgentTurn:
        """Planeja e executa o retorno seguro a (0,0), depois sai."""
        if pos == (0, 0):
            res = self.world.climb()
            self.finished = True
            self.victory = self.world.has_gold
            why = "De volta à origem com o ouro: sair da caverna conclui a missão."
            self.kb.log_decision(step_no, pos, "climb", pos, why)
            return AgentTurn("climb", res.message, why, done=True, won=self.victory)

        if not self.plan:
            path = self.planner.safe_path(self.kb, pos, (0, 0))
            if path is None:  # fallback: aceita risco mínimo
                path = self.planner.risk_aware_path(self.kb, pos, (0, 0))
            if path is None or len(path) < 2:
                return self._give_up(pos, step_no)
            self.plan = path[1:]
            why = f"Com o ouro em mãos, planejando retorno a (0,0) por rota segura ({len(path)-1} passos)."
            self.intent = "Retornando a (0,0) para sair com o ouro."
            self.kb.log_decision(step_no, pos, "plan_return", (0, 0), why)
        return self._follow_plan(pos, step_no, "Retornando a (0,0) com o ouro.")

    def _give_up(self, pos: Coord, step_no: int) -> AgentTurn:
        """Sem caminho viável: tenta voltar à origem e sair."""
        if pos == (0, 0):
            res = self.world.climb()
            self.finished = True
            why = "Sem rota segura para o ouro; saindo da caverna para preservar a pontuação."
            self.kb.log_decision(step_no, pos, "climb", pos, why)
            return AgentTurn("climb", res.message, why, done=True, won=False)
        path = self.planner.safe_path(self.kb, pos, (0, 0))
        if path and len(path) >= 2:
            self.plan = path[1:]
            self.intent = "Abortando: retornando a (0,0)."
            return self._follow_plan(pos, step_no, "Sem opções: retornando para sair.")
        self.finished = True
        return AgentTurn("stuck", "Agente sem rota segura disponível.", self.intent,
                         done=True, won=False)

    # ------------------------------------------------------------------ #
    # Lógica de flecha
    # ------------------------------------------------------------------ #
    # Limiar de crença para o tiro oportunista no modo móvel.
    OPPORTUNISTIC_SHOOT_THRESHOLD = 0.45

    def _opportunistic_shot(self, pos: Coord, step_no: int) -> Optional[AgentTurn]:
        """Dispara contra a direção de maior crença de Wumpus, se for alta o bastante.

        Para cada direção cardeal varre o raio e mede a maior crença encontrada.
        Se a melhor direção ultrapassa o limiar, atira: um grito mata o Wumpus
        (filtro: ``on_kill``); um erro informa que não há Wumpus naquele raio
        agora (filtro: ``clear_ray``), evitando desperdiçar flechas.
        """
        if self.tracker is None or self.world.arrows <= 0:
            return None
        best_dir: Optional[Direction] = None
        best_max = 0.0
        best_cells: List[Coord] = []
        for direction in Direction:
            dx, dy = direction.vector
            x, y = pos[0] + dx, pos[1] + dy
            ray_max = 0.0
            cells: List[Coord] = []
            while self.world.in_bounds((x, y)):
                cells.append((x, y))
                ray_max = max(ray_max, self.kb.wumpus_prob.get((x, y), 0.0))
                x, y = x + dx, y + dy
            if ray_max > best_max:
                best_max, best_dir, best_cells = ray_max, direction, cells

        if best_dir is None or best_max < self.OPPORTUNISTIC_SHOOT_THRESHOLD:
            return None

        res = self.world.shoot(best_dir)
        why = (
            f"Crença de Wumpus alta para {best_dir.name} ({best_max:.0%}). "
            f"Disparando flecha proativamente para eliminá-lo."
        )
        self.kb.log_decision(step_no, pos, "shoot", None, why)
        if res.scream:
            self.kb.wumpus_killed += 1
            self.tracker.on_kill()
            self.intent = "Wumpus eliminado — caverna mais segura."
        else:
            # Errou: não há Wumpus nesse raio neste instante.
            self.tracker.clear_ray(best_cells)
            self.intent = "Flecha não atingiu; descartando Wumpus naquele raio."
        self.inference.update(self.kb, external_wumpus_prob=self._anticipatory_belief())
        return AgentTurn("shoot", res.message, why)

    def _plan_shot(self, pos: Coord) -> Optional[bool]:
        """Tenta posicionar-se para abater um Wumpus provável.

        Procura o melhor alvo (maior probabilidade de wumpus, ≥ 50%) e uma
        célula segura alinhada de onde atirar. Define ``pending_shot`` e o plano
        de deslocamento até lá. Retorna True se um plano de tiro foi criado.
        """
        if self.world.arrows <= 0:
            return None
        targets = sorted(
            (c for c in (self.kb.confirmed_wumpus | self.kb.possible_wumpus)),
            key=lambda c: self.kb.wumpus_prob.get(c, 0.0),
            reverse=True,
        )
        for target in targets:
            prob = self.kb.wumpus_prob.get(target, 0.0)
            if target not in self.kb.confirmed_wumpus and prob < 0.5:
                continue
            shooting = self._find_shooting_cell(pos, target)
            if shooting is None:
                continue
            shoot_cell, direction = shooting
            if shoot_cell == pos:
                self.pending_shot = (target, direction)
                self.intent = f"Mirando o Wumpus em {target}."
                return True
            path = self.planner.safe_path(self.kb, pos, shoot_cell)
            if path and len(path) >= 2:
                self.plan = path[1:]
                self.pending_shot = (target, direction)
                self.intent = f"Posicionando-se em {shoot_cell} para abater Wumpus em {target}."
                return True
        return None

    def _find_shooting_cell(
        self, pos: Coord, target: Coord
    ) -> Optional[Tuple[Coord, Direction]]:
        """Encontra uma célula segura alinhada com ``target`` para disparar."""
        tx, ty = target
        # candidatos: a própria posição e todas as células seguras alinhadas
        candidates = [pos] + sorted(self.kb.safe_cells)
        best: Optional[Tuple[int, Coord, Direction]] = None
        for s in candidates:
            sx, sy = s
            if s == target:
                continue
            direction: Optional[Direction] = None
            if sx == tx and sy != ty:
                direction = Direction.NORTH if ty > sy else Direction.SOUTH
            elif sy == ty and sx != tx:
                direction = Direction.EAST if tx > sx else Direction.WEST
            if direction is None:
                continue
            if s != pos and s not in self.kb.safe_cells:
                continue
            # O raio até o alvo deve passar só por células seguras, para que um
            # eventual grito seja atribuível ao alvo (sem wumpus oculto antes).
            if not all(c in self.kb.safe_cells for c in self._intermediate_cells(s, target)):
                continue
            dist = abs(sx - pos[0]) + abs(sy - pos[1])
            if best is None or dist < best[0]:
                best = (dist, s, direction)
        if best is None:
            return None
        return best[1], best[2]

    def _intermediate_cells(self, pos: Coord, target: Coord) -> List[Coord]:
        """Células estritamente entre ``pos`` e ``target`` (mesma linha/coluna)."""
        px, py = pos
        tx, ty = target
        cells: List[Coord] = []
        if px == tx:
            step = 1 if ty > py else -1
            for y in range(py + step, ty, step):
                cells.append((px, y))
        elif py == ty:
            step = 1 if tx > px else -1
            for x in range(px + step, tx, step):
                cells.append((x, py))
        return cells

    def _ray_clear_to(self, pos: Coord, target: Coord, direction: Direction) -> bool:
        """True se o caminho da flecha até ``target`` só passa por células seguras.

        Garante que nenhum wumpus oculto (ou suspeito) está mais próximo que o
        alvo — condição para atribuir com certeza o abate ao alvo.
        """
        if not self._aligned(pos, target, direction):
            return False
        return all(c in self.kb.safe_cells for c in self._intermediate_cells(pos, target))

    def _aligned(self, pos: Coord, target: Coord, direction: Direction) -> bool:
        """Confere se, de ``pos``, o alvo está na linha de ``direction``."""
        dx, dy = direction.vector
        x, y = pos
        x, y = x + dx, y + dy
        while self.world.in_bounds((x, y)):
            if (x, y) == target:
                return True
            x, y = x + dx, y + dy
        return False
