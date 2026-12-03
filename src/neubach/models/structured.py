"""Structured background model (plan 4.1, 8.33): prompt part, activation from the measured dose, constant.

Counts of spectral bin i in a second with live time L:

    L * [ exp( f_i(x) + sum_m g_im * log M_m ) + sum_k w_ik * a_k + c_i ]

- prompt part: f is a small network of where the satellite is and how it points (``GEO``: rigidity, latitude,
  longitude, ascending or not, elevation of the pointing above the Earth's limb, Sun angle, time since and until
  the SAA): inputs that do not leave their range when the orbit decays. M are measured rates (the monitors), entering
  as a power law, so that outside their range the prediction follows them.
- activation: a_k are the states of the measured dose (scripts/physics_study/dose_states.py), w >= 0.
- c >= 0: what follows neither (long-lived and intrinsic radioactivity).

Fitted by scripts/m2/fit.py (Poisson likelihood, all bins together); ``Saved`` applies a fitted model to the arrays
of a cache (scripts/m2/cache.py).
"""
from pathlib import Path

import numpy as np
import torch

from neubach.data import dataset as D

N = D.N_SPEC
GEO = ["cor", "lat", "lon", "ascending", "elv", "dye_elv", "sun_ang", "sunshine", "t_saa", "tn_saa"]
ELV_EDGE = 10.0          # degrees: the fit sees the field at least this far above the limb (mask_wide)


def geometry(x: np.ndarray, names: list[str]) -> np.ndarray:
    """Inputs of the prompt network from the columns ``names`` of ``x``: bounded, periodic where they are angles."""
    c = {n: x[:, names.index(n)].astype(np.float64) for n in GEO}
    lon = np.deg2rad(c["lon"])
    cols = [np.log(np.clip(c["cor"], 0.5, None)), c["lat"] / 43.0, np.sin(lon), np.cos(lon), np.sin(2 * lon), np.cos(2 * lon), c["ascending"],
            np.clip(c["elv"], -90, 180) / 90.0, np.clip(c["dye_elv"], -90, 180) / 90.0, c["sun_ang"] / 180.0, c["sunshine"],
            np.log1p(np.clip(c["t_saa"], 0, 2e4) / 300.0), np.log1p(np.clip(c["tn_saa"], 0, 2e4) / 300.0)]
    return np.column_stack(cols).astype(np.float32)


def monitors(x: np.ndarray, names: list[str], which: list[str]) -> np.ndarray:
    """Logarithms of the monitors ``which`` (columns ``names`` of ``x``); a rate that is not positive counts as 0.001."""
    if not which:
        return np.zeros((len(x), 0), np.float32)
    return np.log(np.clip(np.asarray(x[:, [names.index(m) for m in which]], dtype=np.float64), 1e-3, None)).astype(np.float32)


class Model(torch.nn.Module):
    def __init__(self, n_geo: int, n_mon: int, n_state: int, mean_rate: torch.Tensor, width: int = 128):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n_geo, width), torch.nn.SiLU(), torch.nn.Linear(width, width), torch.nn.SiLU(),
                                       torch.nn.Linear(width, width), torch.nn.SiLU(), torch.nn.Linear(width, N))
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.log(0.6 * mean_rate))
            self.net[-1].weight.mul_(0.1)
        self.gamma = torch.nn.Parameter(torch.zeros(n_mon, N))
        inv = lambda v: torch.log(torch.expm1(v))                       # noqa: E731, inverse of softplus
        self.w = torch.nn.Parameter(inv(0.3 * mean_rate / max(n_state, 1)).repeat(max(n_state, 1), 1))
        self.c = torch.nn.Parameter(inv(0.1 * mean_rate))
        self.n_state = n_state

    def parts(self, geo, mon, states):
        prompt = torch.exp(self.net(geo) + mon @ self.gamma)
        act = states @ torch.nn.functional.softplus(self.w) if self.n_state else torch.zeros_like(prompt)
        const = torch.nn.functional.softplus(self.c).expand_as(prompt)
        return prompt, act, const

    def forward(self, geo, mon, states):
        return sum(self.parts(geo, mon, states))


def neighbour_factors(start: np.ndarray, counts: np.ndarray, pred: np.ndarray, usable: np.ndarray, targets: np.ndarray,
                      days: float = 30.0, wide: float = 120.0, least: int = 3, before: bool = False) -> np.ndarray:
    """What blank-sky observations near in time say the model gets wrong, bin by bin (experiment 0013).

    ``start`` [observation], ``counts`` and ``pred`` [observation, bin]: the good time of blank-sky observations summed,
    predicted by the same fit as the targets; ``usable``: which of them may be used (not the ones the fit of a
    cross-prediction left out together with the target). ``targets``: start times. For every target the factor
    observed / predicted of the usable observations between half a day and ``days`` away, weighted with
    exp(-distance / (days / 3)); with fewer than ``least`` of them the window is ``wide``; with still fewer the
    factor is 1. ``before``: only observations that start before the target (what is known when it is taken).
    The structured model has one set of coefficients for eight years; what it misses changes slowly (gain, solar
    cycle, a line whose history is not exactly a sum of the states), and the neighbours measure it."""
    out = np.ones((len(targets), counts.shape[1]))
    for i, t in enumerate(targets):
        dt = (start - t) / 86400.0
        for window in (days, wide):
            near = usable & (np.abs(dt) > 0.5) & ((dt < 0) if before else True) & (np.abs(dt) < window)
            if near.sum() >= least:
                w = np.exp(-np.abs(dt[near]) / (window / 3.0))
                out[i] = (w[:, None] * counts[near]).sum(0) / np.clip((w[:, None] * pred[near]).sum(0), 1e-9, None)
                break
    return out


class Saved:
    """A fitted model with the scales of its inputs (``model.pt`` of scripts/m2/fit.py)."""

    def __init__(self, path: Path, device: str | None = None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        s = torch.load(path, map_location=self.dev, weights_only=False)
        self.monitors, self.use_states = list(s["monitors"]), len(s["state_mu"]) > 0
        self.geo_mu, self.geo_sd, self.mon_mu, self.state_mu = (np.asarray(s[k], np.float32) for k in ("geo_mu", "geo_sd", "mon_mu", "state_mu"))
        self.model = Model(len(self.geo_mu), len(self.mon_mu), len(self.state_mu), torch.ones(N)).to(self.dev)
        self.model.load_state_dict(s["state"])
        self.model.eval()

    def rate(self, x: np.ndarray, names: list[str], states: np.ndarray, step: int = 262144, edge: bool = False) -> np.ndarray:
        """Predicted counts per second of live time [row, bin]; NaN where an input or a state is missing.
        ``edge``: seconds below the elevations of the fit (the Earth in or near the field: ``ELV_EDGE``) are predicted
        with the two elevations at that edge, as trees do outside their range, instead of letting the network
        extrapolate; the occultation monitor then calibrates what the Earth in the field changes (experiment 0011)."""
        out = np.empty((len(x), N), np.float32)
        T = lambda v: torch.as_tensor(v, dtype=torch.float32, device=self.dev)   # noqa: E731
        with torch.no_grad():
            for a in range(0, len(x), step):
                part = np.asarray(x[a:a + step])
                if edge:
                    part = part.copy()
                    for n in ("elv", "dye_elv"):
                        j = names.index(n)
                        part[:, j] = np.fmax(part[:, j], ELV_EDGE) + 0 * part[:, j]      # a missing elevation stays missing
                g = (geometry(part[:, [names.index(n) for n in GEO]], GEO) - self.geo_mu) / self.geo_sd
                m = monitors(part, names, self.monitors) - self.mon_mu
                st = np.asarray(states[a:a + step], np.float32) / self.state_mu if self.use_states else np.zeros((len(part), 0), np.float32)
                out[a:a + step] = self.model(T(g), T(m), T(st)).cpu().numpy()
        return out
