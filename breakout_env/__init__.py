"""
breakout_env - the Pixel Breakout environment.

    THIS PACKAGE IS A BLACK BOX. Use only what is listed below; you don't need to read or change its files.

The game: 5 rows x 8 bricks, a paddle and a ball, 3 balls per game. Every decision lasts 1/15 of a second.
The agent sees only the screen: the last 2 gray screens of 48 x 48 pixels.

    Observation   numpy uint8 array, shape (2, 48, 48), values 0..255 (obs[0] = previous screen, obs[1] = now)
    Action        0 = stay, 1 = left, 2 = right
    Reward        +1 for every brick broken, -1 for every lost ball
    Episode end   terminated: the 3rd ball is lost.  truncated: 3000 decisions (200 seconds) have passed

What you can use:

    BreakoutEnv(seed=None, render_mode=None)       one game, the Gymnasium API (reset / step / render)
                                                   (also gymnasium.make("PixelBreakout-v0") after importing)
    BreakoutVecEnv(n_envs=64, seed=0)              many games at once - much faster for training
    evaluate(policy, games=64, seed=123)           play full games without randomness and report the scores
    export_onnx(model, path)                       save your trained PyTorch network for the web page
    show_game(agents)                              the web page (inside a Streamlit app)
    OBS_SHAPE, N_ACTIONS, ACTIONS                  (2, 48, 48), 3, ["stay", "left", "right"]
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import _config as _C
from ._game import Breakout as _Breakout
from ._game import tracker as _tracker

__all__ = ["BreakoutEnv", "BreakoutVecEnv", "evaluate", "export_onnx", "show_game",
           "OBS_SHAPE", "N_ACTIONS", "ACTIONS"]

OBS_SHAPE = (_C.FRAMES, _C.SCREEN, _C.SCREEN)
N_ACTIONS = len(_C.ACTIONS)
ACTIONS = list(_C.ACTIONS)

try:                                        # Gymnasium is optional: with it, BreakoutEnv is a real gymnasium.Env
    import gymnasium as _gym
    from gymnasium import spaces as _spaces
    _Base = _gym.Env
except ImportError:                         # pragma: no cover
    _gym, _spaces, _Base = None, None, object


def _check_actions(actions, n):
    a = np.asarray(actions)
    if a.shape != (n,):
        raise ValueError(f"expected {n} actions (one per game), got an array of shape {a.shape}")
    if not np.issubdtype(a.dtype, np.integer):
        if not np.all(np.mod(a, 1) == 0):
            raise ValueError("actions must be whole numbers: 0 (stay), 1 (left) or 2 (right)")
        a = a.astype(int)
    if a.min() < 0 or a.max() >= N_ACTIONS:
        raise ValueError("actions must be 0 (stay), 1 (left) or 2 (right)")
    return a


# ======================================================================================== one game
class BreakoutEnv(_Base):
    """One game of Breakout with the Gymnasium API.

        env = BreakoutEnv()
        obs, info = env.reset(seed=0)
        obs, reward, terminated, truncated, info = env.step(action)

    info: {"bricks": bricks broken in this step, "lost_ball": True if a ball was lost in this step,
           "score": bricks broken in this game so far, "lives": balls left}
    render_mode="rgb_array": env.render() returns the screen as a (192, 192, 3) image (4x larger).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}

    def __init__(self, seed: int | None = None, render_mode: str | None = None):
        if _spaces is not None:
            self.observation_space = _spaces.Box(0, 255, OBS_SHAPE, np.uint8)
            self.action_space = _spaces.Discrete(N_ACTIONS)
        self.render_mode = render_mode
        self._seed = seed
        self._g = None

    def reset(self, *, seed: int | None = None, options=None):
        if seed is None and not getattr(self, "_seeded", False):
            seed = self._seed
        self._seeded = True
        if _gym is not None:
            super().reset(seed=seed)
            rng = self.np_random
        else:                                # pragma: no cover
            if seed is not None or not hasattr(self, "_rng"):
                self._rng = np.random.default_rng(seed)
            rng = self._rng
        self._g = _Breakout(1, int(rng.integers(2 ** 31)))
        self._done = False
        return self._g.observe()[0].copy(), self._info(0, False)

    def step(self, action):
        if self._g is None:
            raise RuntimeError("call reset() before step()")
        if self._done:
            raise RuntimeError("the game is over: call reset() to start a new one")
        a = _check_actions([action], 1)
        reward, lost, done = self._g.step(a, autoreset=False)
        bricks = int(reward[0] + lost[0])                    # reward = bricks - lost balls
        terminated = bool(done[0] and self._g.lives[0] <= 0)
        truncated = bool(done[0]) and not terminated
        self._done = bool(done[0])
        return self._g.observe()[0].copy(), float(reward[0]), terminated, truncated, self._info(bricks, bool(lost[0]))

    def _info(self, bricks, lost):
        g = self._g
        return {"bricks": bricks, "lost_ball": lost, "score": int(g.score[0]), "lives": int(g.lives[0])}

    def render(self):
        if self._g is None:
            return None
        scr = self._g.observe()[0, -1]
        img = np.repeat(np.repeat(scr, 4, axis=0), 4, axis=1)
        return np.stack([img] * 3, axis=-1)

    def close(self):
        self._g = None


if _gym is not None and "PixelBreakout-v0" not in _gym.registry:
    _gym.register(id="PixelBreakout-v0", entry_point="breakout_env:BreakoutEnv")


# ======================================================================================== many games
class BreakoutVecEnv:
    """Many games at once (all the games run together in NumPy - this is what makes training fast).

        envs = BreakoutVecEnv(n_envs=64, seed=0)
        obs, info = envs.reset()                     # obs: (64, 2, 48, 48) uint8
        obs, reward, terminated, truncated, info = envs.step(actions)    # actions: (64,) ints

    Every returned value has one entry per game: reward (n,) float32, terminated (n,) bool, truncated (n,) bool.
    A game that ends starts again by itself: for that game, obs is already the first screen of its new game.
    info: {"bricks": (n,) bricks broken in this step,  "lost_ball": (n,) True where a ball was lost,
           "score": (n,) bricks in the current game,   "lives": (n,) balls left,
           "final_score": (n,) the score of the game that just ended (-1 where no game ended),
           "final_obs": {game index: the last observation of the game that just ended} (for truncated games)}
    """

    def __init__(self, n_envs: int = 64, seed: int = 0):
        self.n_envs = int(n_envs)
        self.observation_shape = OBS_SHAPE
        self.n_actions = N_ACTIONS
        self._seed = seed
        self._g = None

    def reset(self, seed: int | None = None):
        self._g = _Breakout(self.n_envs, self._seed if seed is None else seed)
        n = self.n_envs
        return self._g.observe().copy(), {"bricks": np.zeros(n, int), "lost_ball": np.zeros(n, bool),
                                          "score": self._g.score.copy(), "lives": self._g.lives.copy(),
                                          "final_score": np.full(n, -1), "final_obs": {}}

    def step(self, actions):
        if self._g is None:
            raise RuntimeError("call reset() before step()")
        a = _check_actions(actions, self.n_envs)
        g = self._g
        score_before, lives_before = g.score.copy(), g.lives.copy()
        reward, lost, done = g.step(a)
        bricks = (reward + lost).astype(int)
        terminated = done & (lives_before - lost <= 0)
        truncated = done & ~terminated
        final = np.where(done, score_before + bricks, -1)
        info = {"bricks": bricks, "lost_ball": lost.copy(), "score": g.score.copy(), "lives": g.lives.copy(),
                "final_score": final, "final_obs": g.final_frames}
        return g.observe().copy(), reward.astype(np.float32), terminated, truncated, info


# ======================================================================================== evaluation
def _as_policy(policy):
    """A function obs (n, 2, 48, 48) uint8 -> actions (n,). Accepts a PyTorch network too."""
    if isinstance(policy, str):
        return policy
    try:
        import torch
        if isinstance(policy, torch.nn.Module):
            net = policy

            def act(obs):
                dev = next(net.parameters()).device
                was = net.training
                net.eval()
                with torch.no_grad():
                    out = net(torch.as_tensor(obs, device=dev).float())
                net.train(was)
                logits = out[0] if isinstance(out, (tuple, list)) else out
                return logits.argmax(-1).cpu().numpy()
            return act
    except ImportError:                     # pragma: no cover
        pass
    return policy


def evaluate(policy, games: int = 64, seed: int = 123, verbose: bool = False) -> dict:
    """Play `games` full games (3 balls each, at most 200 seconds) and report how well the policy plays.

    policy: a PyTorch network (it gets a float tensor (n, 2, 48, 48) of pixel values 0..255 and returns the
            3 action scores, or (scores, value); the highest score is played), or any function
            obs (n, 2, 48, 48) uint8 -> actions (n,), or "random", or "scripted" (a player that cheats: it
            reads the ball's position from the game's memory instead of the pixels)
    Returns {"mean_bricks", "min_bricks", "max_bricks", "lost_balls_per_game", "full_time_share", "scores"}.
    The same seed gives the same serves, so two policies can be compared fairly.
    """
    pol = _as_policy(policy)
    g = _Breakout(games, seed)
    rng = np.random.default_rng(seed)
    scores, lostb, full = np.full(games, -1), np.zeros(games, int), np.zeros(games, bool)
    finished = np.zeros(games, bool)
    while not finished.all():
        if pol == "random":
            a = rng.integers(0, N_ACTIONS, games)
        elif pol == "scripted":
            a = _tracker(g)
        else:
            a = _check_actions(pol(g.observe().copy()), games)
        before, lives, steps = g.score.copy(), g.lives.copy(), g.steps.copy()
        reward, lost, done = g.step(a)
        live = ~finished
        lostb += (lost & live)
        new = done & live
        scores[new] = before[new] + (reward + lost)[new].astype(int)
        full[new] = steps[new] + 1 >= _C.MAX_STEPS
        finished |= done
    res = {"mean_bricks": float(scores.mean()), "min_bricks": int(scores.min()), "max_bricks": int(scores.max()),
           "lost_balls_per_game": float(lostb.mean()), "full_time_share": float(full.mean()), "scores": scores}
    if verbose:
        print(f"{games} games: {res['mean_bricks']:.1f} bricks per game (min {res['min_bricks']}, "
              f"max {res['max_bricks']}), {res['lost_balls_per_game']:.2f} balls lost per game, "
              f"{res['full_time_share']:.0%} played the full 200 s")
    return res


# ======================================================================================== export
def export_onnx(model, path, check: bool = True) -> Path:
    """Save a trained PyTorch network as an .onnx file, for the web page (show_game).

    The network must take a float tensor of shape (batch, 2, 48, 48) with pixel values 0..255 and return the
    3 action scores (logits) for stay / left / right, or a tuple whose first item is the 3 scores (for example
    (logits, value)). Only the action scores are saved: the web page plays the highest one.
    """
    import torch

    class _Policy(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, obs):
            out = self.net(obs)
            return out[0] if isinstance(out, (tuple, list)) else out

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    was = model.training
    model = model.cpu().eval()
    wrapped = _Policy(model).eval()
    dummy = torch.as_tensor(np.random.default_rng(0).integers(0, 256, (2, *OBS_SHAPE)), dtype=torch.float32)
    with torch.no_grad():
        ref = wrapped(dummy)
    if tuple(ref.shape) != (2, N_ACTIONS):
        raise ValueError(f"the network should return {N_ACTIONS} scores per screen pair, got shape "
                         f"{tuple(ref.shape)} for a batch of 2")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(wrapped, (dummy,), str(path), input_names=["obs"], output_names=["logits"],
                          dynamic_axes={"obs": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
                          dynamo=False)
    model.train(was)
    if check:
        try:
            import onnxruntime as ort
        except ImportError:
            ort = None
        if ort is not None:
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            got = sess.run(None, {"obs": dummy.numpy()})[0]
            err = float(np.abs(got - ref.numpy()).max())
            if err > 1e-3:
                raise RuntimeError(f"the exported file doesn't match the network (difference {err:.2g})")
    return path


# ======================================================================================== the web page
_component = None


def show_game(agents=None, height: int | None = None, key: str = "breakout"):
    """Show the game in a Streamlit app: race against your agent, or watch it play.

    agents: {"name shown on the page": "path/to/network.onnx", ...} in the order to show them
            (the first one is chosen at the start). Without agents, the AI is a simple scripted player.
    Works the same with  streamlit run app.py  on your laptop and on Streamlit Community Cloud.
    """
    import base64

    import streamlit.components.v1 as components

    global _component
    if _component is None:
        _component = components.declare_component("breakout_game", path=str(Path(__file__).parent / "_web"))
    nets = []
    for name, p in (agents or {}).items():
        p = Path(p)
        if not p.exists():
            raise FileNotFoundError(f"No network file at {p}. Export one with breakout_env.export_onnx(model, '{p}')")
        nets.append({"name": str(name), "onnx": base64.b64encode(p.read_bytes()).decode("ascii")})
    return _component(agents=nets, key=key, default=None, **({"height": height} if height else {}))
