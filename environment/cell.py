"""Definição de uma célula do Mundo de Wumpus.

Cada célula guarda tanto a *verdade do mundo* (poço, wumpus, ouro) quanto as
*percepções* que um agente sentiria ao visitá-la (brisa, cheiro, brilho). A
separação é importante: o agente NUNCA acessa os campos de verdade diretamente,
apenas as percepções da célula em que se encontra.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Cell:
    """Representa uma única célula do tabuleiro.

    Attributes:
        pit: Há um poço nesta célula.
        wumpus: Há um wumpus nesta célula.
        gold: Há ouro nesta célula.
        breeze: Percepção de brisa (poço em célula adjacente).
        stench: Percepção de cheiro (wumpus em célula adjacente).
        glitter: Percepção de brilho (ouro nesta célula).
        visited: O agente já esteve fisicamente nesta célula.
    """

    pit: bool = False
    wumpus: bool = False
    gold: bool = False

    breeze: bool = False
    stench: bool = False
    glitter: bool = False

    visited: bool = False

    @property
    def is_lethal(self) -> bool:
        """True se entrar nesta célula mata o agente (poço ou wumpus vivo)."""
        return self.pit or self.wumpus

    @property
    def is_empty(self) -> bool:
        """True se a célula não contém nenhum elemento de mundo."""
        return not (self.pit or self.wumpus or self.gold)
