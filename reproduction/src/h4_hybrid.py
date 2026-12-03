"""H4: we experiment using a hybrid MLP+KAN setup"""

import sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import pandas as pd

# From existing code: KAN, make_mlp, kan_params, mlp_params, rmse, SEEDS, RES, threads, logger.
from common import *

# Reuse r4's optimizer loop and 1D peak helpers for consistency on H4
from r4_continual import adam_fit, target as peaks, region as peak_region, STEPS as F_STEPS, LR


#MLP first, KAN after
class MLPtoKAN(nn.Module):
    """Input -> Linear -> tanh -> KAN layer  -> output."""
    def __init__(self, d_in, hidden, g=5, k=3, seed=0):
        super().__init__(); torch.manual_seed(seed)
        self.lin = nn.Linear(d_in, hidden)
        self.kan = KAN(width=[hidden, 1], grid=g, k=k, seed=seed, auto_save=False)  # g = grid size, k = spline order
    def forward(self, x):
        # tanh squashes the Linear output into [-1, 1], the default spline grid range.
        return self.kan(torch.tanh(self.lin(x)))

# KAN first
class KANtoMLP(nn.Module):
    """Input -> KAN layer -> SiLU -> Linear head  -> output."""
    def __init__(self, d_in, hidden, g=5, k=3, seed=0):
        super().__init__(); torch.manual_seed(seed)
        self.kan = KAN(width=[d_in, hidden], grid=g, k=k, seed=seed, auto_save=False)
        self.head = nn.Linear(hidden, 1)
    def forward(self, x):
        return self.head(F.silu(self.kan(x)))

KINDS = ("MLP", "KAN", "MLP->KAN", "KAN->MLP")

def fast_kan(m):
    if hasattr(m, "speed"):
        m.speed()
    for mod in m.modules():
        if hasattr(mod, "symbolic_enabled"):
            mod.symbolic_enabled = False
        if hasattr(mod, "save_act"):
            mod.save_act = False
    return m

def build(kind, d, hidden, g, seed):
    # hidden is the parameter we tune
    if kind == "MLP": return make_mlp([d, hidden, hidden, 1], seed)                          # 2 hidden layers
    if kind == "KAN": return fast_kan(KAN(width=[d, hidden, 1], grid=g, k=3, seed=seed, auto_save=False))
    if kind == "MLP->KAN": return fast_kan(MLPtoKAN(d, hidden, g, 3, seed))
    if kind == "KAN->MLP": return fast_kan(KANtoMLP(d, hidden, g, 3, seed))
    raise ValueError(kind)

def n_params(m):
    # count parameters the same way as previous experiments
    # we use kan_params() for KAN parts and  plain count for thelLinear parts
    lin = lambda mod: sum(p.numel() for p in mod.parameters())
    if isinstance(m, MLPtoKAN): return lin(m.lin) + kan_params(m.kan)
    if isinstance(m, KANtoMLP): return kan_params(m.kan) + lin(m.head)
    return kan_params(m) if hasattr(m, "get_params") else mlp_params(m)  

_cache = {}
def match(kind, d, target, g=5, hmax=64):
    key = (kind, d, target, g)
    if key not in _cache:
        _cache[key] = min(range(1, hmax + 1), key=lambda h: abs(n_params(build(kind, d, h, g, 0)) - target))
    return _cache[key]

def time_per_step(m, x, y, n=30, warm=5, lr=1e-2):
    params = m.get_params() if hasattr(m, "get_params") else list(m.parameters())
    o = torch.optim.Adam(params, lr=lr); ts = []
    for i in range(warm + n):
        t0 = time.perf_counter(); o.zero_grad(); l = torch.mean((m(x) - y) ** 2); l.backward(); o.step()
        if i >= warm: ts.append(time.perf_counter() - t0)
    return sorted(ts)[len(ts) // 2]



TASKS = {"x*y": (2, lambda x: x[:, :1] * x[:, 1:2]),
         "exp(sin(pi x)+y^2)": (2, lambda x: torch.exp(torch.sin(torch.pi * x[:, :1]) + x[:, 1:2] ** 2)),
         "20-D": (20, lambda x: torch.exp(0.01 * torch.sum(torch.sin(torch.pi * x / 2) ** 2, 1, keepdim=True)))}
BUDGETS = (150, 300, 600)   # target parameter counts
G_ACC = 5                   # KAN grid size for the accuracy test
STEPS_ACC = 2000            # Adam steps per model
NTR = 1000; NTE = 1000      # train / test points

def acc(seed):
    # For one seed: train every model at every budget on every task; record the test RMSE, params, and time per step. 
    out = []
    for name, (d, f) in TASKS.items():
        g = torch.Generator().manual_seed(seed)   # same data for every model within a seed
        xtr = 2 * torch.rand(NTR, d, generator=g) - 1; xte = 2 * torch.rand(NTE, d, generator=g) - 1; ytr, yte = f(xtr), f(xte)
        for B in BUDGETS:
            for kind in KINDS:
                h = match(kind, d, B, G_ACC); m = build(kind, d, h, G_ACC, seed)
                adam_fit(m, xtr, ytr, STEPS_ACC, LR)
                with torch.no_grad(): e = float(rmse(m(xte), yte))
                out.append(dict(task=name, seed=seed, budget=B, kind=kind, hidden=h, params=n_params(m), test_rmse=e,
                                sec_per_step=time_per_step(m, xtr, ytr)))
    return out


# 1D forgettubg from r4_continual.py
# Five Gaussian peaks are shown one phase at a time. After the last phase we measure
# error on the four earlier peaks. A model that forgets less has a lower number.
FKINDS = ("KAN(r4)", "MLP(r4)", "MLP->KAN", "KAN->MLP")

def build_forget(kind, seed):
    if kind == "KAN(r4)": return fast_kan(KAN(width=[1, 1], grid=200, k=3, seed=seed, auto_save=False))   # r4's exact KAN
    if kind == "MLP(r4)": return make_mlp([1, 16, 10, 1], seed)                                  # r4's exact MLP
    return build(kind, 1, 8, 20, seed)   # hybrids: hidden=8, G=20 (~220 params, close to r4's models); check printed counts

def forget(seed):
    g = torch.Generator().manual_seed(seed)
    tr = [peak_region(k, 200, g) for k in range(5)]; te = [peak_region(k, 500, g) for k in range(5)]; out = []
    for kind in FKINDS:
        m = build_forget(kind, seed)
        fm = np.zeros((5, 5))                      # Fm[phase, region] = test RMSE on that region after that phase
        for k in range(5):
            adam_fit(m, tr[k], peaks(tr[k]), F_STEPS, LR)      # train ONLY on phase k's data
            with torch.no_grad():
                for j in range(5): fm[k, j] = float(rmse(m(te[j]), peaks(te[j])))
        # Control part, train on all five regions at once. If the model can't fit this either, the problem is capacity, not forgetting.
        mj = build_forget(kind, seed); xa = torch.cat(tr); adam_fit(mj, xa, peaks(xa), F_STEPS * 3, LR)
        with torch.no_grad(): joint = float(np.mean([float(rmse(mj(te[j]), peaks(te[j]))) for j in range(5)]))
        out.append(dict(kind=kind, seed=seed, params=n_params(m),
                        old_rmse_after_last=fm[4, :4].mean(),   # forgetting: error on peaks 1-4 after phase 5
                        newest_rmse=fm[4, 4],                   # how well it fits the peak it just learned
                        joint_rmse=joint))                      # floor from the joint-training control
    return out

def smoke():
    # build each model, print width / params / output shape / time per step. Run this before anything else.
    for kind in KINDS:
        h = match(kind, 2, 300, G_ACC); m = build(kind, 2, h, G_ACC, 0); x = torch.rand(64, 2) * 2 - 1
        y = m(x); print(f"{kind:9s} hidden={h:2d} params={n_params(m):4d} out_shape={tuple(y.shape)} sec/step={time_per_step(m, x, y.detach()):.4f}")

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke": smoke(); sys.exit()
    threads(2); log = logger(f"h4_{mode}"); rows = []     # threads(2) / logger come from common.py, as in the other scripts
    for s in SEEDS:
        log(f"seed {s}"); rows += acc(s) if mode == "acc" else forget(s)
    df = pd.DataFrame(rows); df.to_csv(f"{RES}/h4_{mode}_per_seed.csv", index=False)   # per-seed rows: one stuck seed can dominate a mean
    keys = ["task", "budget", "kind"] if mode == "acc" else ["kind"]
    summ = df.groupby(keys).median(numeric_only=True).drop(columns=["seed"])           # report the median across seeds
    summ.to_csv(f"{RES}/h4_{mode}_median.csv"); print(summ.to_string())
    