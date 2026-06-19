"""Teste headless: roda o agente em muitos mundos sem interface gráfica.

Serve como verificação rápida da lógica (inferência, planejamento, flecha) e
imprime estatísticas agregadas de desempenho.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import KnowledgeBasedAgent
from environment import World


def run_one(size: int, pit_prob: float, num_wumpus: int, seed: int) -> dict:
    world = World(size=size, pit_probability=pit_prob, num_wumpus=num_wumpus, seed=seed)
    agent = KnowledgeBasedAgent(world, pit_prior=pit_prob)
    for _ in range(2000):  # limite de segurança
        turn = agent.step()
        if turn.done:
            break
    return {
        "won": world.has_gold and world.escaped,
        "got_gold": world.has_gold,
        "escaped": world.escaped,
        "dead": not world.alive,
        "score": world.score,
        "steps": world.steps,
    }


def main() -> None:
    configs = [
        (4, 0.18, 1),
        (6, 0.18, 1),
        (8, 0.15, 2),
        (10, 0.15, 2),
    ]
    grand_total = 0
    grand_win = 0
    for size, pit, nw in configs:
        wins = gold = dead = escaped = 0
        total_score = 0
        n = 60
        for seed in range(n):
            r = run_one(size, pit, nw, seed)
            wins += r["won"]
            gold += r["got_gold"]
            dead += r["dead"]
            escaped += r["escaped"]
            total_score += r["score"]
        grand_total += n
        grand_win += wins
        print(
            f"size={size:2d} pit={pit:.2f} wumpus={nw} | "
            f"vitórias(ouro+saída)={wins:3d}/{n} "
            f"ouro={gold:3d} mortes={dead:3d} saídas={escaped:3d} "
            f"score_médio={total_score / n:7.1f}"
        )
    print(f"\nTaxa de vitória global: {grand_win}/{grand_total} = {grand_win/grand_total:.1%}")


if __name__ == "__main__":
    main()
