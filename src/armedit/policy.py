"""MLP policies in plain PyTorch, loaded from Stable-Baselines3 checkpoints without SB3.

Hidden layers are named L1, L2, ... An intervention hooks in after a hidden layer's activation.
`output` says how the last layer becomes an action:
    argmax    discrete: pick the highest score (DQN Q-values, PPO logits)
    tanh      continuous, squashed to [-1, 1] (SAC, TD3)
    identity  continuous, raw (PPO continuous mean; the env clips)
"""

import io
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)   # tiny networks: thread pools cost more than they save

ACTIVATIONS = {"relu": torch.relu, "tanh": torch.tanh}


class MLPPolicy(nn.Module):
    def __init__(self, sizes, activation="relu", output="argmax"):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.activation, self.output = activation, output
        self._act = ACTIVATIONS[activation]
        self.interventions = []      # list of fn(acts_dict_layer, layer_name, tensor, obs) applied in order
        # units appended by `add_unit` edits: {layer: {name: {"units": [i, ...], "signs": [+1, -1], "shape": ...}}}
        self.added_units = {}

    @property
    def hidden_names(self):
        return [f"L{i + 1}" for i in range(len(self.layers) - 1)]

    @property
    def hidden_sizes(self):
        return {f"L{i + 1}": l.out_features for i, l in enumerate(self.layers[:-1])}

    @property
    def discrete(self):
        return self.output == "argmax"

    def forward(self, x, obs=None, return_acts=False):
        """x: tensor (n, obs_dim). obs: the same states as numpy, for conditional interventions."""
        acts = {}
        for fn in self.interventions:          # interventions on the raw inputs use the layer name "input"
            x = fn("input", x, obs)
        for i, layer in enumerate(self.layers[:-1]):
            name = f"L{i + 1}"
            x = self._act(layer(x))
            for fn in self.interventions:
                x = fn(name, x, obs)
            acts[name] = x
        raw = self.layers[-1](x)
        return (raw, acts) if return_acts else raw

    def to_action(self, raw):
        if self.output == "argmax":
            return raw.argmax(-1)
        if self.output == "tanh":
            return torch.tanh(raw)
        return raw

    @torch.no_grad()
    def act(self, obs):
        o = np.asarray(obs, dtype=np.float32)[None]
        a = self.to_action(self(torch.as_tensor(o), obs=o))[0]
        return int(a.item()) if self.discrete else a.numpy()


@contextmanager
def intervene(policy, fns):
    saved = list(policy.interventions)
    policy.interventions = saved + list(fns)
    try:
        yield policy
    finally:
        policy.interventions = saved


# ---------------------------------------------------------------- loaders

def _sb3_state_dict(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        return torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)


def _build(sd, names, activation, output):
    W = [sd[n + ".weight"] for n in names]
    sizes = [W[0].shape[1]] + [w.shape[0] for w in W]
    p = MLPPolicy(sizes, activation, output)
    for layer, n in zip(p.layers, names):
        layer.weight.data.copy_(sd[n + ".weight"])
        layer.bias.data.copy_(sd[n + ".bias"])
    return p.eval()


def _linear_keys(sd, prefix):
    idx = sorted({int(k[len(prefix):].split(".")[0]) for k in sd if k.startswith(prefix) and k.endswith(".weight")})
    return [f"{prefix}{i}" for i in idx]


def load_sb3(zip_path, algo, activation=None, discrete=None):
    """algo: dqn | ppo | a2c | sac | td3 | ddpg. Activation defaults to SB3's defaults
    (ReLU for dqn/sac/td3/ddpg, tanh for ppo/a2c); it isn't stored in the weights."""
    sd = _sb3_state_dict(zip_path)
    algo = algo.lower()
    if algo == "dqn":
        return _build(sd, _linear_keys(sd, "q_net.q_net."), activation or "relu", "argmax")
    if algo in ("ppo", "a2c"):
        names = _linear_keys(sd, "mlp_extractor.policy_net.") + ["action_net"]
        if discrete is None:
            discrete = "log_std" not in sd
        return _build(sd, names, activation or "tanh", "argmax" if discrete else "identity")
    if algo == "sac":
        return _build(sd, _linear_keys(sd, "actor.latent_pi.") + ["actor.mu"], activation or "relu", "tanh")
    if algo in ("td3", "ddpg"):
        return _build(sd, _linear_keys(sd, "actor.mu."), activation or "relu", "tanh")
    raise ValueError(f"unsupported algo {algo}")


def load_hub(repo, filename, algo, **kw):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError('load_hub needs huggingface-hub: uv add "armedit[hub]"') from e
    return load_sb3(Path(hf_hub_download(repo, filename)), algo, **kw)


def save_torch(policy, path):
    torch.save({"state_dict": policy.state_dict(), "sizes": [policy.layers[0].in_features] +
                [l.out_features for l in policy.layers], "activation": policy.activation,
                "output": policy.output, "added_units": getattr(policy, "added_units", {}) or {}}, path)


def load_torch(path):
    ck = torch.load(path, weights_only=False)
    p = MLPPolicy(ck["sizes"], ck["activation"], ck["output"])
    p.load_state_dict(ck["state_dict"])
    p.added_units = ck.get("added_units") or {}
    return p.eval()


def describe(policy):
    return {"layers": [policy.layers[0].in_features] + [l.out_features for l in policy.layers],
            "hidden": policy.hidden_sizes, "activation": policy.activation, "output": policy.output,
            "action_type": "discrete" if policy.discrete else "continuous",
            "parameters": int(sum(p.numel() for p in policy.parameters()))}
