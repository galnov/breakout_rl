"""
Training the agent with PPO, from the screen's pixels only.

    python -m agent.train                   # full training: 10 million decisions (on a Colab GPU, about an hour)
    python -m agent.train --steps 300000    # a short test run (a few minutes on a laptop)

The agent uses the environment only through its API:
    envs = BreakoutVecEnv(n_envs=64)        64 games at once
    obs, info = envs.reset()                obs: (64, 2, 48, 48) uint8
    obs, reward, terminated, truncated, info = envs.step(actions)

A training round:
  1. play: 64 games x 128 decisions = 8,192 samples, sampling actions from the network's probabilities
  2. GAE: how much better each action turned out than the value head expected (gamma 0.99, lambda 0.95)
     A lost ball ends the "episode" for learning: it is the moment the agent should learn to avoid
  3. learn: 4 passes over the samples in minibatches of 1,024, clipped PPO objective + entropy bonus

Outputs (in models/):
    agent.pt / agent.onnx                   the best network (the .onnx file is the one the web page plays)
    agent_<steps>.pt / .onnx                the network at earlier stages ("learning stages" on the web page)
    training_curves.png
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from breakout_env import BreakoutVecEnv, evaluate, export_onnx

from .model import PixelNet, save

MODELS = Path(__file__).resolve().parent.parent / "models"

HP = dict(n_envs=64, n_steps=128, lr=2.5e-4, gamma=0.99, lam=0.95, clip=0.1, epochs=4, minibatch=1024,
          ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5)
SNAPSHOTS = (200_000, 1_000_000, 3_000_000)        # save the network at these points (learning stages)
EVAL_EVERY = 25                                    # updates


def ppo_update(model, opt, batch):
    obs, act, old_logp, adv, ret = batch
    B = len(ret)
    stats = []
    for _ in range(HP["epochs"]):
        perm = torch.randperm(B, device=obs.device)
        for i in range(0, B, HP["minibatch"]):
            j = perm[i:i + HP["minibatch"]]
            a_adv = (adv[j] - adv[j].mean()) / (adv[j].std() + 1e-8)
            logits, v = model(obs[j])
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(act[j])
            ratio = torch.exp(logp - old_logp[j])
            pg = -torch.min(ratio * a_adv, torch.clamp(ratio, 1 - HP["clip"], 1 + HP["clip"]) * a_adv).mean()
            ent = dist.entropy().mean()
            v_loss = ((v - ret[j]) ** 2).mean()
            loss = pg - HP["ent_coef"] * ent + HP["vf_coef"] * v_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), HP["max_grad_norm"])
            opt.step()
            stats.append((pg.item(), v_loss.item(), ent.item()))
    return np.mean(stats, axis=0)


def keep(model, name, **extra):
    """Save the network for PyTorch (.pt) and for the web page (.onnx)."""
    save(model, MODELS / f"{name}.pt", **extra)
    export_onnx(model, MODELS / f"{name}.onnx")
    model.train()


def plot(h, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(h["steps"], h["train"], color="#3d5a80", label="training games (with exploration)")
    ax.plot(h["eval_steps"], h["eval"], "o-", ms=3, color="#e76f51", label="evaluation (no randomness)")
    ax.set_xlabel("decisions (millions)")
    ax.set_title("Bricks per game (3 balls)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Train a Breakout agent from pixels with PPO")
    ap.add_argument("--steps", type=int, default=10_000_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N, T = HP["n_envs"], HP["n_steps"]
    n_updates = max(1, args.steps // (N * T))

    envs = BreakoutVecEnv(n_envs=N, seed=args.seed)
    obs, _ = envs.reset()
    model = PixelNet().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"], eps=1e-5)
    snaps = [s for s in SNAPSHOTS if s < args.steps]
    finished_games, best = [], -1.0
    h = {"steps": [], "train": [], "eval_steps": [], "eval": []}
    t0 = time.time()
    print(f"Training on {dev}: {n_updates} updates x {N * T:,} decisions = {n_updates * N * T / 1e6:.2f} million")

    for u in range(1, n_updates + 1):
        for g in opt.param_groups:                                   # the learning rate goes down to 0
            g["lr"] = HP["lr"] * (1 - (u - 1) / n_updates)
        O = torch.zeros((T, N, *obs.shape[1:]), dtype=torch.uint8, device=dev)
        A = torch.zeros((T, N), dtype=torch.long, device=dev)
        LP, V, R, D = (torch.zeros((T, N), device=dev) for _ in range(4))
        # ---------- 1. play ----------
        for t in range(T):
            o = torch.as_tensor(obs, device=dev)
            with torch.no_grad():
                logits, v = model(o)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
            obs, reward, terminated, truncated, info = envs.step(a.cpu().numpy())
            finished_games += info["final_score"][info["final_score"] >= 0].tolist()
            O[t], A[t], LP[t], V[t] = o, a, dist.log_prob(a), v
            R[t] = torch.as_tensor(reward, device=dev)
            end = info["lost_ball"] | terminated | truncated            # a lost ball ends the episode for learning
            D[t] = torch.as_tensor(end, device=dev)
        # ---------- 2. GAE ----------
        with torch.no_grad():
            _, last_v = model(torch.as_tensor(obs, device=dev))
        adv = torch.zeros((T, N), device=dev)
        gae = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            next_v = last_v if t == T - 1 else V[t + 1]
            alive = 1 - D[t]
            delta = R[t] + HP["gamma"] * next_v * alive - V[t]
            gae = delta + HP["gamma"] * HP["lam"] * alive * gae
            adv[t] = gae
        ret = adv + V
        flat = lambda x: x.reshape((N * T, *x.shape[2:]))
        # ---------- 3. learn ----------
        _, _, ent = ppo_update(model, opt, tuple(flat(x) for x in (O, A, LP, adv, ret)))

        steps = u * N * T
        while snaps and steps >= snaps[0]:
            keep(model, f"agent_{snaps[0]:08d}", steps=steps)
            print(f"  saved a learning stage: models/agent_{snaps[0]:08d}.onnx")
            snaps.pop(0)
        if u % 5 == 0 and finished_games:
            h["steps"].append(steps / 1e6)
            h["train"].append(float(np.mean(finished_games[-200:])))
        if u % EVAL_EVERY == 0 or u == n_updates:
            res = evaluate(model, games=32)
            model.train()
            h["eval_steps"].append(steps / 1e6)
            h["eval"].append(res["mean_bricks"])
            star = ""
            if u < n_updates // 2 or res["mean_bricks"] >= best:       # in the second half: keep the best
                if u >= n_updates // 2:
                    best, star = res["mean_bricks"], "  * best"
                keep(model, "agent", steps=steps, eval_bricks=res["mean_bricks"])
            tb = np.mean(finished_games[-200:]) if finished_games else 0.0
            print(f"update {u:4d}/{n_updates} | {steps / 1e6:5.2f}M | training games {tb:6.1f} bricks | "
                  f"evaluation {res['mean_bricks']:6.1f} bricks | entropy {ent:.2f} | {time.time() - t0:5.0f} s{star}")
            plot(h, MODELS / "training_curves.png")
    print(f"\nDone. The best network is in models/agent.pt and models/agent.onnx")
    print("Next:  python -m agent.evaluate   then   streamlit run app.py")


if __name__ == "__main__":
    main()
