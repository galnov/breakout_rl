"""
How good is the trained agent?

    python -m agent.evaluate

Every saved network plays 64 full games (3 balls each) without randomness, next to two baselines:
a random player, and a scripted player that cheats - it reads the ball's position from the game's memory,
while the agent only sees pixels. All of them get the same serves (the same seed), so the comparison is fair.
"""
from pathlib import Path

from breakout_env import evaluate

from .model import load

MODELS = Path(__file__).resolve().parent.parent / "models"


def line(name, r):
    print(f"  {name:<36} {r['mean_bricks']:7.1f} bricks per game   (min {r['min_bricks']:3d}, max {r['max_bricks']:3d})"
          f"   balls lost {r['lost_balls_per_game']:.2f}   full 200 s: {r['full_time_share']:4.0%}")


def main():
    print("\n64 games each, 3 balls per game\n")
    line("random", evaluate("random"))
    for path in sorted(MODELS.glob("agent_*.pt")) + sorted(MODELS.glob("agent.pt")):
        model, ck = load(path)
        line(f"{path.stem} ({ck['steps'] / 1e6:.1f}M decisions)", evaluate(model))
    line("scripted (reads the ball from memory)", evaluate("scripted"))


if __name__ == "__main__":
    main()
