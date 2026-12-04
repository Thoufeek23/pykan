
"""H3: does forgetting get worse in 2D? I used 4 Gaussian bumps (one per quadrant), 4 phases, one quadrant per phase.
Code mirrors that of r4_continual.py so the numbers are comparable:
  Adam lr=1e-2, 
  1500 full-batch steps per phase, same for all models; 
  KAN grid fixed (no grid update during training).
Models: KAN [2,5,1] and KAN [2,1,1] (G=20, k=3) vs MLP [2,16,16,1]. 
Control: joint training on all four quadrants.

"""
import sys, json
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
from r4_continual import adam_fit   # same optimizer loop as the 1D experiment
 
CEN = [(0.5, 0.5), (-0.5, 0.5), (-0.5, -0.5), (0.5, -0.5)]   # phase order: TR, TL, BL, BR
SIG = 0.15; STEPS = 1500; LR = 1e-2; G = 20; NTR = 400; NTE = 500
MODELS = ("KAN[2,5,1]", "KAN[2,1,1]", "MLP")
 
def target(x):
    return sum(torch.exp(-((x[:, :1] - cx) ** 2 + (x[:, 1:] - cy) ** 2) / (2 * SIG ** 2)) for cx, cy in CEN)
 
def region(k, n, g):
    """n uniform points in quadrant k (phase k)."""
    sgn = torch.tensor([[1.0 if CEN[k][0] > 0 else -1.0, 1.0 if CEN[k][1] > 0 else -1.0]])
    return torch.rand(n, 2, generator=g) * sgn
 
def build(kind, seed):
    if kind.startswith("KAN"):
        width = [2, 5, 1] if kind == "KAN[2,5,1]" else [2, 1, 1]
        return KAN(width=width, grid=G, k=3, seed=seed, auto_save=False)   # default grid range [-1,1] covers all quadrants
    return make_mlp([2, 16, 16, 1], seed)
 
def n_params(kind, m): return kan_params(m) if kind.startswith("KAN") else mlp_params(m)
 
def run(seed):
    g = torch.Generator().manual_seed(seed)
    tr = [region(k, NTR, g) for k in range(4)]; te = [region(k, NTE, g) for k in range(4)]
    ax = torch.linspace(-1, 1, 40); mesh = torch.stack(torch.meshgrid(ax, ax, indexing="xy"), -1).reshape(-1, 2)
    res = {}
    for kind in MODELS:
        m = build(kind, seed); forget = np.zeros((4, 4)); maps = []   # forget[phase, region] = test RMSE
        for k in range(4):
            adam_fit(m, tr[k], target(tr[k]), STEPS, LR)
            with torch.no_grad():
                if seed == SEEDS[0]: maps.append(m(mesh).reshape(40, 40).tolist())
                for j in range(4): forget[k, j] = rmse(m(te[j]), target(te[j]))
        mj = build(kind, seed); xa = torch.cat(tr); adam_fit(mj, xa, target(xa), STEPS * 4, LR)   # joint-training control
        with torch.no_grad(): joint = [rmse(mj(te[j]), target(te[j])) for j in range(4)]
        res[kind] = dict(params=n_params(kind, m), forget=forget.tolist(), joint=joint, maps=maps)
    return res
 
def analyze(allres):
    plt.rcParams.update({"font.size": 10})
    r0 = allres[0]; fig, axs = plt.subplots(3, 4, figsize=(11, 8.5), sharex=True, sharey=True)
    for row, kind in enumerate(MODELS):
        for k in range(4):
            a = axs[row, k]; a.imshow(np.array(r0[kind]["maps"][k]), extent=(-1, 1, -1, 1), origin="lower", vmin=0, vmax=1.5)
            a.set_title(f"{kind} after phase {k+1}", fontsize=9)
        axs[row, 0].set_ylabel(f"{kind} ({r0[kind]['params']} params)")
    fig.suptitle("H3: 2D continual learning, 4 Gaussian bumps (seed 0; colour clipped at 1.5)"); fig.tight_layout()
    fig.savefig(f"{FIG}/h3_forgetting_2d.png", dpi=150); plt.close(fig)
 
    import pandas as pd; rows, per_seed = [], []
    for kind in MODELS:
        F = np.array([r[kind]["forget"] for r in allres]); J = np.array([np.mean(r[kind]["joint"]) for r in allres])   # F: seeds x phase x region
        old = F[:, 3, :3].mean(1)                                    # mean RMSE on quadrants 1-3 after the last phase
        gap = (F[:, 3, :3] - np.stack([F[:, j, j] for j in range(3)], 1)).mean(1)   # right-after-learning vs after-last-phase
        for s, (o, j_, gp) in enumerate(zip(old, J, gap)): per_seed.append(dict(model=kind, seed_idx=s, old_rmse=o, joint_rmse=j_, retention_gap=gp))
        rows.append(dict(model=kind, params=r0[kind]["params"], old_rmse_mean=old.mean(), old_rmse_std=old.std(), old_rmse_median=np.median(old),
                         joint_rmse_median=np.median(J), ratio_to_joint_median=np.median(old) / np.median(J), retention_gap_mean=gap.mean()))
    try:   # 1D comparison from r4 (old regions after phase 5 vs joint control)
        for kind in ("KAN", "MLP"):
            r4 = json.load(open(f"{RES}/r4_continual.json")); F = np.array([r[kind]["forget"] for r in r4]); J = np.array([np.mean(r[kind]["joint"]) for r in r4])
            old = F[:, 4, :4].mean(1)
            rows.append(dict(model=f"{kind} 1D (r4)", params=r4[0][kind]["params"], old_rmse_mean=old.mean(), old_rmse_std=old.std(), old_rmse_median=np.median(old),
                             joint_rmse_median=np.median(J), ratio_to_joint_median=np.median(old) / np.median(J)))
    except FileNotFoundError: print("r4_continual.json not found; skipping 1D comparison rows")
    df = pd.DataFrame(rows); df.to_csv(f"{RES}/h3_forgetting_2d.csv", index=False); print(df.to_string())
    pd.DataFrame(per_seed).to_csv(f"{RES}/h3_forgetting_2d_per_seed.csv", index=False)   # per-seed: one stuck seed can dominate a mean
 
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "replot": analyze(json.load(open(f"{RES}/h3_forgetting_2d.json"))); sys.exit()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(SEEDS)   # optional: how many seeds to run
    threads(2); log = logger("h3_forgetting_2d"); allres = []
    for s in SEEDS[:n]: log(f"seed {s}"); allres.append(run(s))
    json.dump(allres, open(f"{RES}/h3_forgetting_2d.json", "w")); analyze(allres)