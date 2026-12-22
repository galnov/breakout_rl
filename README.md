# Pixel Breakout RL: an agent that learns Breakout from the screen's pixels

A final project in reinforcement learning. The **environment** (the game) is given to you as a black box.
Your job is the **agent**: a neural network in PyTorch that learns to play from nothing but the pixels and
the score, trained with deep RL. The finished agent is published on a web page (Streamlit), where anyone
can race it or watch it play.

```
breakout_rl/
├── breakout_env/          THE ENVIRONMENT - a black box: use its API, don't change its files
├── agent/                 THE AGENT - your work
│   ├── model.py           the network (PyTorch)
│   ├── train.py           training with PPO
│   ├── evaluate.py        how well every saved network plays, compared with baselines
│   └── export.py          .pt -> .onnx for the web page (training does this by itself)
├── models/                the trained networks (.pt for PyTorch, .onnx for the web page)
├── app.py                 the web page (Streamlit)
├── notebooks/train_colab.ipynb   training on a Colab GPU
├── requirements.txt       what the web page needs (Streamlit Cloud reads this file)
└── requirements-train.txt what training on your laptop or Colab needs
```

---

## 1. The environment (`breakout_env`)

The game: 5 rows of 8 bricks, a paddle and a ball. 3 balls per game. When all the bricks are broken, a new
wall appears. A game ends after 3 lost balls, or after 200 seconds (3,000 decisions).

| | |
|---|---|
| **Observation** | `numpy.uint8` array of shape `(2, 48, 48)`, values 0–255: the previous screen and the current one, in gray |
| **Action** | `0` stay, `1` left, `2` right. One decision every 1/15 of a second |
| **Reward** | `+1` for every brick broken, `-1` for every lost ball |
| **End of episode** | `terminated`: the 3rd ball was lost. `truncated`: 3,000 decisions passed |

The agent is never told where the ball or the paddle is. It has to find them in the pixels.

### One game: the Gymnasium API

```python
from breakout_env import BreakoutEnv

env = BreakoutEnv(seed=0)                       # or: gymnasium.make("PixelBreakout-v0")
obs, info = env.reset()
done = False
while not done:
    action = env.action_space.sample()          # your agent decides here
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
print(info["score"], "bricks")
```

`info` = `{"bricks": bricks broken in this step, "lost_ball": True/False, "score": bricks in this game, "lives": balls left}`.
With `BreakoutEnv(render_mode="rgb_array")`, `env.render()` returns the screen as a 192 × 192 color image.

### Many games at once: for training

Deep RL needs millions of decisions. `BreakoutVecEnv` runs many games together (about 190,000 decisions a
second on one laptop core), so the network can be fed a batch of observations at a time.

```python
from breakout_env import BreakoutVecEnv

envs = BreakoutVecEnv(n_envs=64, seed=0)
obs, info = envs.reset()                         # obs: (64, 2, 48, 48) uint8
obs, reward, terminated, truncated, info = envs.step(actions)    # actions: 64 ints
```

* `reward`, `terminated`, `truncated`: arrays with one value per game
* A game that ends **starts again by itself**: for that game, `obs` is already the first screen of its new game
* `info`: `"bricks"`, `"lost_ball"`, `"score"`, `"lives"` (arrays), `"final_score"` (the score of the game
  that just ended, `-1` where no game ended), `"final_obs"` (`{game index: last observation}` for the games
  that just ended)

### Evaluation

```python
from breakout_env import evaluate

evaluate(model, games=64, verbose=True)          # your PyTorch network: plays its highest-scoring action
evaluate("random", verbose=True)                 # baseline: random moves
evaluate("scripted", verbose=True)               # baseline that cheats: it reads the ball's position from memory
```

Returns `{"mean_bricks", "min_bricks", "max_bricks", "lost_balls_per_game", "full_time_share", "scores"}`.
The same `seed` gives the same serves, so different players are compared fairly.

### The web page

```python
from breakout_env import export_onnx, show_game

export_onnx(model, "models/agent.onnx")          # after training
show_game({"Fully trained": "models/agent.onnx"})    # in app.py
```

**The one rule your network must follow** (for `evaluate`, `export_onnx` and the web page): it gets a float
tensor of shape `(batch, 2, 48, 48)` with pixel values 0–255, and returns the 3 action scores (logits), or a
tuple whose first item is the action scores, such as `(logits, value)`. Everything inside is up to you.

---

## 2. The agent (`agent/`)

The sample agent is a CNN trained with PPO:

```
2 screens 48x48 ──► conv 6x6, stride 3, 16 filters + ReLU ──► 16 x 15 x 15
                ──► conv 3x3, stride 2, 32 filters + ReLU ──► 32 x 7 x 7
                ──► dense 256 + ReLU ──┬──► policy: 3 scores (stay / left / right)
                                       └──► value: how many points to expect from here
```

**Why 2 screens?** One screen shows where the ball is, but not where it is going. Two screens show its
direction and speed. (DeepMind's Atari player used 4.)

**A training round:** 64 games play 128 decisions each (8,192 samples), sampling actions from the network's
probabilities. GAE (γ = 0.99, λ = 0.95) estimates how much better each action was than expected. A lost ball
ends the "episode" for learning, since that is the moment to learn to avoid. Then 4 passes over the samples
in minibatches of 1,024, with the clipped PPO objective (10%) and an entropy bonus (0.01) that keeps it
exploring.

### Running it

```bash
python -m venv venv
source venv/bin/activate                # Windows: venv\Scripts\activate
pip install -r requirements-train.txt

python -m agent.train --steps 300000    # a quick test: a few minutes on a laptop
python -m agent.train                   # the full training: 10 million decisions
python -m agent.evaluate
streamlit run app.py                    # the web page, on your laptop
```

The full training takes about an hour on a Colab GPU (`notebooks/train_colab.ipynb`), and longer on a
laptop's CPU. Training saves the best network as `models/agent.pt` + `models/agent.onnx`, and earlier stages
as `models/agent_<steps>.pt/.onnx` (the "learning stages" on the web page).

### Results of the sample agent

64 games each, 3 balls per game, at most 200 seconds:

| Player | Bricks per game | Balls lost per game |
|---|---|---|
| random | 4.1 | 3.00 |
| network after 0.2M decisions | 17.8 | 3.00 |
| network after 1M | 95.4 | 2.61 |
| network after 3M | 150.6 | 0.45 |
| **final network** | **153.3** | 0.42 |
| scripted: reads the ball's position from memory | 138.6 | 0.12 |

The network beats the scripted player, which "cheats" by reading the ball's position: it learned to **aim**,
hitting the ball with the edge of the paddle to send it where the bricks are.
