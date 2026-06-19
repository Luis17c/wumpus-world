"""Ponto de entrada do Mundo de Wumpus.

Executa a interface gráfica com um agente baseado em conhecimento. Parâmetros do
mundo são configuráveis por linha de comando.

Exemplos:
    python main.py
    python main.py --size 8 --wumpus 2 --pits 0.15
    python main.py --size 4 --seed 42 --auto
    python main.py --moving-wumpus
    python main.py --agents 2 --mode coop
    python main.py --agents 3 --mode comp --size 8 --wumpus 2
"""

from __future__ import annotations

import argparse

from gui import GameWindow, MultiGameWindow


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mundo de Wumpus — Agente Inteligente")
    p.add_argument("--size", type=int, default=10, help="Tamanho do tabuleiro (4 a 12).")
    p.add_argument("--pits", type=float, default=0.1, help="Densidade de poços (0..1).")
    p.add_argument("--wumpus", type=int, default=2, help="Número de wumpus.")
    p.add_argument("--arrows", type=int, default=None, help="Número de flechas (padrão = nº de wumpus).")
    p.add_argument("--seed", type=int, default=None, help="Semente de geração (reprodutível).")
    p.add_argument("--auto", action="store_true", help="Iniciar em modo automático.")
    p.add_argument("--moving-wumpus", action="store_true",
                   help="Wumpus se movimenta (raciocínio por filtro Bayesiano/HMM).")
    p.add_argument("--wumpus-interval", type=int, default=3,
                   help="Wumpus se move a cada N turnos do agente (padrão 3).")
    p.add_argument("--wumpus-stay", type=float, default=0.3,
                   help="Probabilidade de o Wumpus ficar parado num turno de movimento.")
    p.add_argument("--agents", type=int, default=2,
                   help="Número de agentes (>=2 ativa o modo multiagente).")
    p.add_argument("--mode", choices=["coop", "comp"], default="coop",
                   help="Modo multiagente: coop (cooperativo) ou comp (competitivo).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    size = max(4, min(12, args.size))

    if args.agents >= 2:
        # Modo multiagente — suporta Wumpus móvel (cada agente com seu filtro).
        window = MultiGameWindow(
            size=size,
            pit_probability=args.pits,
            num_wumpus=max(1, args.wumpus),
            num_agents=args.agents,
            cooperative=(args.mode == "coop"),
            num_arrows=args.arrows,
            seed=args.seed,
            moving_wumpus=args.moving_wumpus,
            wumpus_move_interval=args.wumpus_interval,
            wumpus_stay_prob=args.wumpus_stay,
        )
        if args.auto:
            window.auto = True
        window.run()
        return

    window = GameWindow(
        size=size,
        pit_probability=args.pits,
        num_wumpus=max(1, args.wumpus),
        num_arrows=args.arrows,
        seed=args.seed,
        moving_wumpus=args.moving_wumpus,
        wumpus_move_interval=args.wumpus_interval,
        wumpus_stay_prob=args.wumpus_stay,
    )
    if args.auto:
        window.auto = True
    window.run()


if __name__ == "__main__":
    main()
