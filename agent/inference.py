"""Mecanismo de inferência do agente.

Combina dois níveis de raciocínio sobre a Base de Conhecimento:

1. **Inferência lógica simbólica** — as cinco regras do enunciado, que deduzem
   células seguras, possíveis perigos e perigos *confirmados* a partir das
   percepções (brisa/cheiro) das células visitadas.

2. **Inferência probabilística exata** — quando a lógica não basta para decidir,
   estimamos a probabilidade de poço/wumpus por *contagem de modelos* (model
   counting) sobre a fronteira: enumeram-se todas as configurações de perigo
   consistentes com as observações e marginaliza-se cada célula. Esta é a
   abordagem clássica de Russell & Norvig para o Mundo de Wumpus.

As duas camadas são reconciliadas: probabilidade 0 ⇒ seguro; probabilidade 1 ⇒
confirmado; valores intermediários ⇒ possível perigo, com risco numérico usado
no planejamento.
"""

from __future__ import annotations

from itertools import product
from typing import Dict, List, Optional, Set, Tuple

from .knowledge_base import KnowledgeBase

Coord = Tuple[int, int]

# Acima deste número de variáveis livres, a contagem exata fica cara; usamos
# então uma aproximação local independente. Na prática a fronteira raramente
# passa disso.
MAX_EXACT_VARS = 40


class InferenceEngine:
    """Atualiza a KB aplicando regras lógicas e cálculo probabilístico."""

    # Limiar de crença abaixo do qual uma célula é tratada como "segura o
    # bastante" no modo de Wumpus móvel (não há garantia lógica de segurança).
    SAFE_BELIEF_THRESH = 0.14

    def __init__(self, pit_prior: float, total_wumpus: int) -> None:
        """Cria o motor.

        Args:
            pit_prior: Probabilidade a priori de uma célula conter poço.
            total_wumpus: Número total de wumpus no mundo.
        """
        self.pit_prior = pit_prior
        self.total_wumpus = total_wumpus
        # Quando True, o Wumpus é dinâmico: sua localização vem de um filtro
        # Bayesiano externo (não das regras lógicas permanentes).
        self.dynamic_wumpus = False

    # ================================================================== #
    # Entrada principal
    # ================================================================== #
    def update(self, kb: KnowledgeBase,
               external_wumpus_prob: Optional[Dict[Coord, float]] = None) -> None:
        """Recalcula todo o conhecimento derivado a partir das observações.

        O método é idempotente: parte sempre das percepções registradas nas
        células visitadas e reconstrói os conjuntos derivados. Isso evita
        estados inconsistentes e facilita o replay.

        Args:
            kb: Base de conhecimento a atualizar.
            external_wumpus_prob: No modo de Wumpus móvel, a crença de
                localização fornecida pelo filtro Bayesiano. Substitui a
                inferência lógica/probabilística estática de Wumpus.
        """
        self._reset_derived(kb)
        self._apply_logical_rules(kb)
        self._compute_pit_probabilities(kb)
        if self.dynamic_wumpus and external_wumpus_prob is not None:
            for cell in kb.all_cells():
                kb.wumpus_prob[cell] = external_wumpus_prob.get(cell, 0.0)
        else:
            self._compute_wumpus_probabilities(kb)
        self._reconcile(kb)

    # ------------------------------------------------------------------ #
    # 0. Limpeza dos conjuntos derivados (mantém o que é factual)
    # ------------------------------------------------------------------ #
    def _reset_derived(self, kb: KnowledgeBase) -> None:
        kb.safe_cells = set(kb.visited_cells)
        kb.possible_pits = set()
        kb.possible_wumpus = set()
        kb.confirmed_pits = set()
        kb.confirmed_wumpus = set()
        kb.frontier_cells = set()
        kb.pit_prob = {p: 0.0 for p in kb.visited_cells}
        kb.wumpus_prob = {p: 0.0 for p in kb.visited_cells}

        # Fronteira = células não visitadas adjacentes a alguma visitada.
        for v in kb.visited_cells:
            for n in kb.neighbors(v):
                if n not in kb.visited_cells:
                    kb.frontier_cells.add(n)

    # ------------------------------------------------------------------ #
    # 1-5. Regras lógicas simbólicas
    # ------------------------------------------------------------------ #
    def _apply_logical_rules(self, kb: KnowledgeBase) -> None:
        """Aplica as cinco regras de inferência lógica do enunciado."""
        pit_free: Set[Coord] = set(kb.visited_cells)
        wumpus_free: Set[Coord] = set(kb.visited_cells) | kb.dead_wumpus

        # No modo de Wumpus móvel, a ausência de cheiro só vale para o instante
        # presente — não é uma garantia permanente. Por isso as regras de
        # Wumpus (2, 4 e a confirmação por candidato único) são desativadas e a
        # crença sobre o Wumpus passa a vir do filtro Bayesiano. O raciocínio
        # sobre poços permanece lógico e sound (poços são estáticos).
        dyn = self.dynamic_wumpus

        # --- Regras 1 e 2: ausência de percepção propaga segurança ----------
        for pos, obs in kb.observations.items():
            if not obs.breeze:  # Regra 1: sem brisa ⇒ vizinhos sem poço
                pit_free.update(kb.neighbors(pos))
            if not dyn and not obs.stench:  # Regra 2: sem cheiro ⇒ vizinhos sem wumpus
                wumpus_free.update(kb.neighbors(pos))

        # --- Regras 3 e 4: presença de percepção sugere perigo --------------
        for pos, obs in kb.observations.items():
            if obs.breeze:  # Regra 3: brisa ⇒ vizinho desconhecido pode ter poço
                for n in kb.neighbors(pos):
                    if n not in kb.visited_cells and n not in pit_free:
                        kb.possible_pits.add(n)
            if not dyn and obs.stench:  # Regra 4: cheiro ⇒ vizinho pode ter wumpus
                for n in kb.neighbors(pos):
                    if n not in kb.visited_cells and n not in wumpus_free:
                        kb.possible_wumpus.add(n)

        # Células provadas livres deixam de ser "possíveis".
        kb.possible_pits -= pit_free
        kb.possible_wumpus -= wumpus_free

        # Uma célula é SEGURA quando está livre de poço E de wumpus. No modo
        # dinâmico, a segurança quanto ao Wumpus é decidida na reconciliação
        # (limiar de crença), então aqui exigimos apenas estar livre de poço.
        for cell in kb.frontier_cells:
            if cell in pit_free and (dyn or cell in wumpus_free):
                kb.safe_cells.add(cell)

        # --- Regra 5: combinar evidências para CONFIRMAR --------------------
        # Se uma célula com brisa tem um único vizinho desconhecido capaz de
        # conter poço, esse vizinho É um poço (resolução por candidato único).
        self._confirm_single_candidate(kb, "breeze", pit_free, kb.confirmed_pits)
        if not dyn:
            self._confirm_single_candidate(kb, "stench", wumpus_free, kb.confirmed_wumpus)

        self._pit_free_cache = pit_free
        self._wumpus_free_cache = wumpus_free

    def _confirm_single_candidate(
        self,
        kb: KnowledgeBase,
        percept: str,
        free_set: Set[Coord],
        target_set: Set[Coord],
    ) -> None:
        """Regra 5: confirma um perigo quando há um único candidato possível."""
        for pos, obs in kb.observations.items():
            if not getattr(obs, percept):
                continue
            candidates = [
                n for n in kb.neighbors(pos)
                if n not in kb.visited_cells and n not in free_set
            ]
            if len(candidates) == 1:
                target_set.add(candidates[0])

    # ------------------------------------------------------------------ #
    # Probabilidades de POÇO via contagem de modelos
    # ------------------------------------------------------------------ #
    def _compute_pit_probabilities(self, kb: KnowledgeBase) -> None:
        # Restrições "≥1 poço" vêm de células visitadas COM brisa.
        constraints: List[Set[Coord]] = []
        forced_free: Set[Coord] = set(self._pit_free_cache)

        for pos, obs in kb.observations.items():
            if obs.breeze:
                unknown_nb = {
                    n for n in kb.neighbors(pos)
                    if n not in kb.visited_cells and n not in forced_free
                }
                constraints.append(unknown_nb)

        probs = self._model_count(kb.frontier_cells, forced_free, constraints, self.pit_prior)
        for cell, p in probs.items():
            kb.pit_prob[cell] = p

    # ------------------------------------------------------------------ #
    # Probabilidades de WUMPUS via contagem de modelos
    # ------------------------------------------------------------------ #
    def _compute_wumpus_probabilities(self, kb: KnowledgeBase) -> None:
        remaining = max(0, self.total_wumpus - kb.wumpus_killed)
        unknown_count = sum(
            1 for c in kb.all_cells()
            if c not in kb.visited_cells and c not in kb.dead_wumpus
        )
        if remaining == 0 or unknown_count == 0:
            for cell in kb.frontier_cells:
                kb.wumpus_prob[cell] = 0.0
            return
        prior = min(0.99, remaining / unknown_count)

        constraints: List[Set[Coord]] = []
        forced_free: Set[Coord] = set(self._wumpus_free_cache)
        for pos, obs in kb.observations.items():
            if obs.stench:
                unknown_nb = {
                    n for n in kb.neighbors(pos)
                    if n not in kb.visited_cells and n not in forced_free
                }
                constraints.append(unknown_nb)

        probs = self._model_count(kb.frontier_cells, forced_free, constraints, prior)
        for cell, p in probs.items():
            kb.wumpus_prob[cell] = p

    # ------------------------------------------------------------------ #
    # Núcleo: contagem exata de modelos sobre a fronteira
    # ------------------------------------------------------------------ #
    def _model_count(
        self,
        frontier: Set[Coord],
        forced_free: Set[Coord],
        constraints: List[Set[Coord]],
        prior: float,
    ) -> Dict[Coord, float]:
        """Marginaliza a probabilidade de perigo por enumeração de modelos.

        Args:
            frontier: Células candidatas (não visitadas, vizinhas de visitadas).
            forced_free: Células comprovadamente livres (prob 0).
            constraints: Cada conjunto exige ≥1 célula verdadeira (perigo).
            prior: Probabilidade a priori de perigo numa célula.

        Returns:
            Mapa ``célula -> probabilidade`` para todas as células da fronteira.
        """
        # IDEIA GERAL (model counting / contagem de modelos):
        # Eu não sei onde estão os poços, mas sei as REGRAS: toda célula visitada
        # com brisa tem pelo menos 1 poço vizinho. Então eu LISTO todas as formas
        # possíveis de espalhar poços que respeitam essas regras (os "modelos"),
        # vejo o peso de cada uma (pela probabilidade a priori) e pergunto, para
        # cada célula: "em que fração desses mundos possíveis ela tem poço?".
        # Essa fração é a probabilidade de poço daquela célula.

        # Começo: célula provada livre = prob 0; o resto começa no valor a priori.
        result: Dict[Coord, float] = {}
        for c in frontier:
            result[c] = 0.0 if c in forced_free else prior

        # As "variáveis" do problema são só as células que aparecem em alguma
        # restrição (vizinhas de uma célula com brisa) e que ainda não provei
        # serem livres. Só preciso testar poço/não-poço nelas.
        free_vars: Set[Coord] = set()
        clean_constraints: List[Set[Coord]] = []
        for cons in constraints:
            cons2 = {c for c in cons if c not in forced_free}
            clean_constraints.append(cons2)
            free_vars |= cons2

        free_list = sorted(free_vars)
        if not free_list:
            return result  # nada incerto para calcular

        # Testar todas as combinações custa 2^(nº de variáveis). Se for grande
        # demais, troco para uma estimativa aproximada para não travar o jogo.
        if len(free_list) > MAX_EXACT_VARS:
            return self._approximate(result, free_list, clean_constraints, prior)

        # idx liga cada célula a uma posição no vetor de verdadeiro/falso.
        idx = {c: i for i, c in enumerate(free_list)}
        total_weight = 0.0                       # soma do peso dos mundos válidos
        true_weight = {c: 0.0 for c in free_list}  # peso dos mundos com poço em c

        # product([False,True], repeat=k) gera TODAS as combinações de poço/não-poço.
        # Ex.: 3 células -> (F,F,F), (F,F,T), (F,T,F), ... (8 combinações).
        for assignment in product([False, True], repeat=len(free_list)):
            # 1) Esse "mundo imaginário" respeita as regras? Toda célula com brisa
            #    precisa ter pelo menos um poço entre seus vizinhos.
            ok = True
            for cons in clean_constraints:
                if cons and not any(assignment[idx[c]] for c in cons):
                    ok = False  # uma brisa ficou sem explicação -> mundo inválido
                    break
            if not ok:
                continue

            # 2) Peso do mundo = produto das probabilidades de cada célula estar
            #    como está (poço = prior, sem poço = 1-prior). Mundos com muitos
            #    poços são menos prováveis.
            weight = 1.0
            for c in free_list:
                weight *= prior if assignment[idx[c]] else (1.0 - prior)

            # 3) Acumulo: peso total e, por célula, o peso dos mundos onde ela tem poço.
            total_weight += weight
            for c in free_list:
                if assignment[idx[c]]:
                    true_weight[c] += weight

        # Probabilidade de poço = (peso dos mundos com poço aqui) / (peso de todos
        # os mundos válidos). É a média ponderada sobre tudo que é possível.
        if total_weight > 0:
            for c in free_list:
                result[c] = true_weight[c] / total_weight
        return result

    def _approximate(
        self,
        result: Dict[Coord, float],
        free_list: List[Coord],
        constraints: List[Set[Coord]],
        prior: float,
    ) -> Dict[Coord, float]:
        """Estimativa local quando a fronteira é grande demais para contagem exata."""
        for cons in constraints:
            k = len(cons)
            if k == 0:
                continue
            # probabilidade aproximada de cada candidato dado que ≥1 tem perigo
            p = 1.0 - (1.0 - prior) ** (1.0 / k) if k > 0 else prior
            for c in cons:
                result[c] = max(result.get(c, prior), p)
        return result

    # ------------------------------------------------------------------ #
    # Reconciliação lógica ↔ probabilística
    # ------------------------------------------------------------------ #
    def _reconcile(self, kb: KnowledgeBase) -> None:
        """Harmoniza conjuntos simbólicos com as probabilidades calculadas."""
        dyn = self.dynamic_wumpus
        for cell in kb.frontier_cells:
            pp = kb.pit_prob.get(cell, self.pit_prior)
            wp = kb.wumpus_prob.get(cell, 0.0)

            if pp >= 0.999:
                kb.confirmed_pits.add(cell)
            if wp >= 0.999:
                kb.confirmed_wumpus.add(cell)

            if dyn:
                # Wumpus móvel: "seguro" = livre de poço E crença de Wumpus baixa.
                # Como a crença varia no tempo, isto é reavaliado a cada turno.
                if pp <= 1e-9 and wp >= self.SAFE_BELIEF_THRESH:
                    kb.safe_cells.discard(cell)
                if wp >= self.SAFE_BELIEF_THRESH:
                    kb.possible_wumpus.add(cell)
            else:
                if pp <= 1e-9 and wp <= 1e-9:
                    kb.safe_cells.add(cell)
                if 1e-9 < wp < 0.999:
                    kb.possible_wumpus.add(cell)

            if 1e-9 < pp < 0.999:
                kb.possible_pits.add(cell)

        # No modo de Wumpus móvel, nenhuma célula é permanentemente segura quanto
        # ao Wumpus: revogamos a segurança de QUALQUER célula (inclusive já
        # visitada/compartilhada) cuja crença atual seja alta. A célula onde o
        # agente está tem crença ~0 (acabou de observar), então é preservada.
        if dyn:
            for cell in list(kb.safe_cells):
                if kb.wumpus_prob.get(cell, 0.0) >= self.SAFE_BELIEF_THRESH:
                    kb.safe_cells.discard(cell)

        # Confirmados não são apenas "possíveis".
        kb.possible_pits -= kb.confirmed_pits
        kb.possible_wumpus -= kb.confirmed_wumpus
        # Seguras nunca são perigo.
        kb.possible_pits -= kb.safe_cells
        kb.possible_wumpus -= kb.safe_cells
