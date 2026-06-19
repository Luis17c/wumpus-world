"""Filtro Bayesiano de localização do Wumpus (variante com Wumpus móvel).

Quando o Wumpus se movimenta, nenhuma célula é *permanentemente* livre de Wumpus:
a dedução lógica clássica (Regra 2) deixa de valer ao longo do tempo. Em vez
disso, mantemos uma **crença probabilística** sobre a posição atual do(s)
Wumpus — um *occupancy grid* atualizado recursivamente, exatamente como um
HMM / filtro de Bayes:

    crença_t  --(predição: modelo de movimento)-->  crença_t⁻
    crença_t⁻ --(correção: evidência de cheiro)-->  crença_t₊₁

A predição **espalha** (difunde) a crença pelos vizinhos segundo o modelo de
movimento do Wumpus; a correção **condiciona** a crença ao cheiro percebido na
célula atual do agente. O raciocínio sobre poços permanece puramente lógico e
correto (poços são estáticos) — este módulo trata apenas do Wumpus dinâmico.
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

Coord = Tuple[int, int]


class WumpusTracker:
    """Estima recursivamente P(Wumpus está em c) para cada célula c."""

    def __init__(self, size: int, num_wumpus: int, stay_prob: float = 0.5,
                 start: Coord = (0, 0)) -> None:
        """Inicializa a crença uniformemente (menos a célula inicial, segura).

        Args:
            size: Lado do tabuleiro.
            num_wumpus: Número de Wumpus vivos no início.
            stay_prob: Probabilidade de o Wumpus permanecer parado num turno de
                movimento (deve casar com o ambiente).
            start: Posição inicial do agente (garantidamente sem Wumpus).
        """
        self.size = size
        self.num_living = num_wumpus
        self.stay_prob = stay_prob
        self.start = start

        cells = [(x, y) for x in range(size) for y in range(size)]
        free = [c for c in cells if c != start]
        base = num_wumpus / max(1, len(free))
        self.belief: Dict[Coord, float] = {c: 0.0 for c in cells}
        for c in free:
            self.belief[c] = base

    # ------------------------------------------------------------------ #
    def neighbors(self, pos: Coord) -> List[Coord]:
        x, y = pos
        cand = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        return [(nx, ny) for nx, ny in cand if 0 <= nx < self.size and 0 <= ny < self.size]

    # ------------------------------------------------------------------ #
    # Correção: condiciona a crença à percepção de cheiro na célula atual
    # ------------------------------------------------------------------ #
    def observe(self, cell: Coord, stench: bool, known_pits: Set[Coord]) -> None:
        """Atualiza a crença com a evidência de cheiro percebida em ``cell``.

        Args:
            cell: Célula onde o agente está (e portanto está vivo: sem Wumpus).
            stench: Há cheiro percebido nesta célula.
            known_pits: Poços confirmados (o Wumpus nunca está sobre um poço).
        """
        # PASSO DE CORREÇÃO (uso a percepção pra "corrigir" minha crença):
        # Estou vivo nesta célula, logo com certeza não tem Wumpus aqui agora.
        self.belief[cell] = 0.0
        nbrs = self.neighbors(cell)

        if not stench:
            # Não sinto cheiro => nenhum vizinho tem Wumpus NESTE instante.
            # Então zero a crença de todos os vizinhos (eles ficam livres por agora).
            for n in nbrs:
                self.belief[n] = 0.0
        else:
            # Cheiro ⇒ ≥1 vizinho contém Wumpus. Condicionamos a crença a esse
            # evento, reforçando a massa sobre os vizinhos elegíveis.
            elig = [n for n in nbrs if n not in known_pits]
            s = sum(self.belief[n] for n in elig)
            if s < 1e-9:
                # Cheiro inesperado (o Wumpus entrou onde acreditávamos vazio):
                # semeia crença uniforme entre os vizinhos plausíveis.
                seed = self.num_living / max(1, len(elig))
                for n in elig:
                    self.belief[n] = min(0.99, seed)
            else:
                # Garante massa esperada ≥1 entre os vizinhos (há Wumpus lá).
                target = max(1.0, s)
                scale = target / s
                for n in elig:
                    self.belief[n] = min(0.99, self.belief[n] * scale)

        self._renormalize(known_pits)

    # ------------------------------------------------------------------ #
    # Predição: aplica o modelo de movimento do Wumpus (difusão)
    # ------------------------------------------------------------------ #
    def predict(self, known_pits: Set[Coord]) -> None:
        """Passo de PREDIÇÃO: o Wumpus se moveu, então espalho minha crença.

        Como o Wumpus anda para um vizinho qualquer, a certeza "borra": se eu
        achava que ele estava numa célula, agora ele pode ter ficado parado ou
        ido para um dos vizinhos. Distribuo a probabilidade de acordo:
        - uma parte (stay_prob) fica na própria célula (ele pode ter ficado);
        - o resto é dividido igualmente entre os vizinhos sem poço.
        """
        new: Dict[Coord, float] = {c: 0.0 for c in self.belief}
        for c, p in self.belief.items():
            if p <= 0.0:
                continue  # célula sem crença não espalha nada
            targets = [n for n in self.neighbors(c) if n not in known_pits]
            new[c] += p * self.stay_prob  # parte que fica parada
            if targets:
                # divide o resto da crença igualmente entre os vizinhos possíveis
                share = p * (1.0 - self.stay_prob) / len(targets)
                for n in targets:
                    new[n] += share
            else:
                new[c] += p * (1.0 - self.stay_prob)  # encurralado: tudo fica
        for pit in known_pits:
            new[pit] = 0.0  # Wumpus nunca está num poço
        self.belief = new

    # ------------------------------------------------------------------ #
    def lookahead(self, known_pits: Set[Coord]) -> Dict[Coord, float]:
        """Retorna a crença prevista para o próximo turno SEM alterar o estado.

        Útil para decisões antecipatórias: uma célula é perigosa se o Wumpus
        está nela agora **ou** pode se mover para ela no próximo turno. Evita
        emboscadas (o agente entra e o Wumpus entra logo em seguida).
        """
        new: Dict[Coord, float] = {c: 0.0 for c in self.belief}
        for c, p in self.belief.items():
            if p <= 0.0:
                continue
            targets = [n for n in self.neighbors(c) if n not in known_pits]
            new[c] += p * self.stay_prob
            if targets:
                share = p * (1.0 - self.stay_prob) / len(targets)
                for n in targets:
                    new[n] += share
            else:
                new[c] += p * (1.0 - self.stay_prob)
        for pit in known_pits:
            new[pit] = 0.0
        return new

    def clear_ray(self, cells: List[Coord]) -> None:
        """Zera a crença ao longo de ``cells`` (flecha passou e não atingiu nada).

        Um disparo que não gera grito é uma observação: não há Wumpus em nenhuma
        daquelas células *neste instante*. Zeramos a crença e renormalizamos; a
        difusão da predição depois reespalha a massa naturalmente.
        """
        for c in cells:
            if c in self.belief:
                self.belief[c] = 0.0
        self._renormalize(set())

    def on_kill(self) -> None:
        """Registra a morte de um Wumpus (após grito): reduz a massa total."""
        self.num_living = max(0, self.num_living - 1)
        if self.num_living == 0:
            for c in self.belief:
                self.belief[c] = 0.0
        else:
            # Reescala a crença para a nova contagem de Wumpus vivos.
            self._renormalize(set())

    def prob(self, cell: Coord) -> float:
        return self.belief.get(cell, 0.0)

    # ------------------------------------------------------------------ #
    def _renormalize(self, known_pits: Set[Coord]) -> None:
        """Reescala a crença para que a massa total = nº de Wumpus vivos."""
        for pit in known_pits:
            self.belief[pit] = 0.0
        total = sum(self.belief.values())
        if self.num_living <= 0 or total <= 1e-12:
            if self.num_living <= 0:
                for c in self.belief:
                    self.belief[c] = 0.0
            return
        k = self.num_living / total
        for c in self.belief:
            self.belief[c] = min(0.999, self.belief[c] * k)
