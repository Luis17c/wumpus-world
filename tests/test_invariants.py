"""Testes de invariantes de correção da inferência.

Invariante central: o agente NUNCA deve morrer ao entrar numa célula que ele
havia classificado como *segura*. Se isso ocorresse, a inferência estaria
deduzindo segurança de forma incorreta (falso-positivo letal).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import KnowledgeBasedAgent
from environment import World


def test_never_dies_on_a_cell_it_called_safe() -> None:
    violations = 0
    runs = 0
    arrow_shots = 0
    for size, pit, nw in [(4, 0.18, 1), (6, 0.18, 1), (8, 0.15, 2),
                          (10, 0.15, 2), (12, 0.13, 3)]:
        for seed in range(80):
            runs += 1
            world = World(size=size, pit_probability=pit, num_wumpus=nw, seed=seed)
            agent = KnowledgeBasedAgent(world, pit_prior=pit)
            arrows0 = world.arrows
            for _ in range(3000):
                before = world.agent_pos
                safe_before = set(agent.kb.safe_cells)  # crença ANTES do passo
                turn = agent.step()
                # Se morreu ao se MOVER para uma célula que ANTES era 'segura'
                if not world.alive and world.agent_pos != before:
                    if world.agent_pos in safe_before:
                        violations += 1
                    break
                if turn.done:
                    break
            arrow_shots += (arrows0 - world.arrows)
    print(f"Execuções: {runs} | flechas disparadas: {arrow_shots} | "
          f"violações de segurança: {violations}")
    assert violations == 0, f"Agente morreu em célula 'segura' {violations}x — bug de inferência!"


if __name__ == "__main__":
    test_never_dies_on_a_cell_it_called_safe()
    print("OK: invariante de segurança preservada em todas as execuções.")
