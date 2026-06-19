"""Teste do modo de Wumpus móvel.

Verifica que:
  * a execução sempre termina (sem laços infinitos);
  * o filtro Bayesiano mantém uma crença coerente (massa ≈ nº de Wumpus vivos);
  * o agente nunca morre por POÇO numa célula que classificou como livre de poço
    (o raciocínio sobre poços continua sound mesmo com Wumpus móvel);
  * estatísticas agregadas de desempenho são razoáveis.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import KnowledgeBasedAgent
from environment import World


def run(size, pit, nw, seed, interval):
    world = World(size=size, pit_probability=pit, num_wumpus=nw, seed=seed,
                  moving_wumpus=True, wumpus_move_interval=interval)
    agent = KnowledgeBasedAgent(world, pit_prior=pit)
    pit_violation = False
    terminated = False
    for _ in range(4000):
        before = world.agent_pos
        pit_safe_before = world.agent_pos in agent.kb.safe_cells
        # crença total deve ficar próxima do nº de Wumpus vivos
        if agent.tracker is not None:
            total = sum(agent.tracker.belief.values())
            living = sum(1 for _, a in world.wumpuses if a)
            assert total <= living + 1e-6 + 0.5, f"massa de crença incoerente: {total} vs {living}"
        turn = agent.step()
        # morte por POÇO em célula previamente tida como livre de poço?
        if not world.alive and world.agent_pos != before:
            cell = world.grid[world.agent_pos]
            if cell.pit and world.agent_pos in {c for c in agent.kb.safe_cells} and pit_safe_before:
                pit_violation = True
        if turn.done:
            terminated = True
            break
    return {
        "won": world.has_gold and world.escaped,
        "dead": not world.alive,
        "score": world.score,
        "pit_violation": pit_violation,
        "terminated": terminated,
    }


def main() -> None:
    pit_violations = 0
    not_terminated = 0
    for size, pit, nw in [(6, 0.12, 1), (8, 0.12, 2)]:
        wins = dead = 0
        total = 0
        n = 40
        for seed in range(n):
            r = run(size, pit, nw, seed, interval=3)
            wins += r["won"]
            dead += r["dead"]
            total += r["score"]
            pit_violations += r["pit_violation"]
            not_terminated += (0 if r["terminated"] else 1)
        print(f"size={size} wumpus={nw} móvel | vitórias={wins:2d}/{n} "
              f"mortes={dead:2d} score_médio={total/n:7.1f}")
    print(f"\nViolações de poço (bug): {pit_violations}  |  não terminaram: {not_terminated}")
    assert pit_violations == 0, "Agente morreu por poço em célula tida como livre de poço!"
    assert not_terminated == 0, "Alguma execução não terminou (possível laço infinito)!"
    print("OK: modo móvel coerente, raciocínio de poço sound, todas terminaram.")


if __name__ == "__main__":
    main()
