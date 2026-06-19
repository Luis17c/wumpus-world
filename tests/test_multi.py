"""Testes da camada multiagente (cooperativo e competitivo).

Verifica que:
  * partidas sempre terminam (sem laços infinitos);
  * nenhum agente morre por POÇO numa célula que sua KB classificou como segura
    (a partilha de conhecimento no modo cooperativo permanece sound);
  * estatísticas agregadas comparando cooperação vs competição.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.coordinator import MultiAgentGame


def play(size, pit, nw, agents, coop, seed):
    game = MultiAgentGame(size=size, pit_probability=pit, num_wumpus=nw,
                          num_agents=agents, cooperative=coop, seed=seed)
    pit_violation = False
    terminated = False
    for _ in range(8000):
        # registra crença de segurança ANTES de cada ação
        i = game.turn_index
        # encontra próximo ativo (mesma lógica do coordenador)
        n = len(game.agents)
        nxt = None
        for k in range(n):
            j = (i + k) % n
            if game.active(j):
                nxt = j
                break
        if nxt is None:
            terminated = True
            break
        ag = game.agents[nxt]
        before = ag.world.agent_pos
        safe_before = set(ag.kb.safe_cells)
        res = game.step_once()
        if res is None:
            terminated = True
            break
        if not ag.world.alive and ag.world.agent_pos != before:
            cell = ag.world.grid[ag.world.agent_pos]
            if cell.pit and ag.world.agent_pos in safe_before:
                pit_violation = True
        if game.finished:
            terminated = True
            break
    team_win = any(v.escaped and v.has_gold for v in game.views)
    rounds = game.rounds
    return {"team_win": team_win, "pit_violation": pit_violation,
            "terminated": terminated, "rounds": rounds}


def main() -> None:
    pit_violations = 0
    not_terminated = 0
    print("Comparativo (40 mundos por configuração):\n")
    for size, pit, nw in [(6, 0.12, 1), (8, 0.12, 2)]:
        coop_wins = comp_wins = 0
        coop_rounds = comp_rounds = 0
        n = 40
        for seed in range(n):
            rc = play(size, pit, nw, agents=2, coop=True, seed=seed)
            rk = play(size, pit, nw, agents=2, coop=False, seed=seed)
            coop_wins += rc["team_win"]
            comp_wins += rk["team_win"]
            coop_rounds += rc["rounds"]
            comp_rounds += rk["rounds"]
            pit_violations += rc["pit_violation"] + rk["pit_violation"]
            not_terminated += (0 if rc["terminated"] else 1) + (0 if rk["terminated"] else 1)
        print(f"size={size} wumpus={nw} | COOP: ouro em {coop_wins:2d}/{n} "
              f"(rounds méd {coop_rounds/n:4.1f})  |  COMP: ouro em {comp_wins:2d}/{n} "
              f"(rounds méd {comp_rounds/n:4.1f})")
    print(f"\nViolações de poço (bug): {pit_violations}  |  não terminaram: {not_terminated}")
    assert pit_violations == 0, "Agente morreu por poço em célula tida como segura!"
    assert not_terminated == 0, "Alguma partida não terminou!"
    print("OK: multiagente coerente, raciocínio de poço sound, todas terminaram.")


if __name__ == "__main__":
    main()
