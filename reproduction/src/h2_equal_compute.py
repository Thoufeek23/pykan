"""H2 (final report): equal training compute / optimizer choice.

Hypothesis: with Adam or an equal compute budget, MLPs close a meaningful part of the gap to KANs.

usage (from reproduction/):
  python src/h2_equal_compute.py run [--seeds 0-9] [--fns exp,xy] [--cap 300] [--workers 2]
  python src/h2_equal_compute.py run --quick         # smoke test, ~1 min
  python src/h2_equal_compute.py analyze

Protocol (fixed before running; see RESULTS.md):
  targets   exp(sin(pi x)+y^2) and x*y on [-1,1]^2; 800 train / 200 validation / 1000 test points, clean labels.
  models    KAN [2,1,1] (exp) / [2,2,1] (x*y), k=3, the R1 recipe: grid extension G=3,5,10,20,50,100, 200 LBFGS steps per grid.
            MLP = best R2 shape for the target (exp: depth 4 width 10, 371 params; x*y: depth 2 width 80, 6801 params), SiLU.
  optim     KAN-LBFGS (paper recipe); MLP-LBFGS (R2 recipe); MLP-Adam lr 1e-3 (the better Adam rate in the earlier H2 pilot).
  compute   each job runs single-threaded; the clock is the process CPU time spent in training only (evaluation excluded),
            capped at --cap CPU-seconds (default 300). This is robust to the shared 2-vCPU Colab VM. float64 throughout
            (pykan's tutorial default; in R1 float32 left 1 of 3, and in H1 4 of 10, KAN seeds in a bad local minimum).
  selection at budget B, each run is represented by its checkpoint with the lowest validation RMSE among those reached
            within B CPU-seconds; "MLP-best" picks LBFGS or Adam per seed by validation RMSE. We report clean test RMSE.
  gap       g = log10(MLP test RMSE / KAN test RMSE) per seed (>0: KAN better).
            reference (paper-style): MLP-LBFGS vs KAN-LBFGS, both at the full budget.
            H2a (optimizer): MLP-best vs KAN at the full budget.
            H2b (equal compute): MLP-best vs KAN at B = 30 CPU-s (also reported at 10 and 100).
  verdict   a part holds for a target if the median gap closes by >= 50% relative to the reference AND a one-sided paired
            Wilcoxon (gap < reference gap) gives p < 0.05. Requires a positive reference gap (else "no gap to close").
            H2 is supported if a part holds on both targets, partially supported if on one.
"""
import sys, os, glob, copy, argparse, contextlib, random
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from common import *

FNS = {"exp": (F_EXP, [2, 1, 1], (4, 10)), "xy": (F_XY, [2, 2, 1], (2, 80))}
METHODS = ["kan_lbfgs", "mlp_lbfgs", "mlp_adam"]
ADAM_LR = 1e-3
GRIDS_H2, KAN_STEPS, KAN_CHUNK = [3, 5, 10, 20, 50, 100], 200, 50
MLP_CHUNK = {"lbfgs": 10, "adam": 200}
CAP, BUDGETS, MAIN_B = 300.0, [10, 30, 100, 300], 30
N_TRAIN, N_VAL = 800, 200
OUT = os.environ.get("H2_OUT", os.path.join(RES, "h2_runs"))


def run_path(fn, method, seed): return os.path.join(OUT, f"{fn}_{method}_seed{seed}.json")


def make_split(f, seed):
    ds = make_ds(f, seed=seed)
    g = torch.Generator().manual_seed(1000 + seed)
    perm = torch.randperm(N_TRAIN + N_VAL, generator=g); tr, va = perm[:N_TRAIN], perm[N_TRAIN:]
    return (ds["train_input"][tr], ds["train_label"][tr], ds["train_input"][va], ds["train_label"][va],
            ds["test_input"], ds["test_label"])


class Clock:
    """Accumulates CPU and wall time spent inside `with clock:` blocks only (training), not in evaluation."""
    def __init__(self): self.cpu = self.wall = 0.0
    def __enter__(self): self._c, self._w = time.process_time(), time.perf_counter()
    def __exit__(self, *a): self.cpu += time.process_time() - self._c; self.wall += time.perf_counter() - self._w


def _recorder(model, data, clock, traj):
    x, y, xv, yv, xt, yt = data
    def rec(**extra):
        with torch.no_grad():
            traj.append(dict(cpu=clock.cpu, wall=clock.wall, train=rmse(model[0](x), y), val=rmse(model[0](xv), yv),
                             test=rmse(model[0](xt), yt), **extra))
    return rec


def run_kan(fn, seed, cap, grids=GRIDS_H2):
    f, width, _ = FNS[fn]; data = make_split(f, seed); x, y = data[0], data[1]
    # pykan evaluates its "test" set every step; give it one validation point so that overhead stays out of the clock
    fit_ds = dict(train_input=x, train_label=y, test_input=data[2][:1], test_label=data[3][:1])
    clock, traj = Clock(), []
    with clock: m = [KAN(width=width, grid=grids[0], k=3, seed=seed, auto_save=False, device=DEVICE)]
    rec = _recorder(m, data, clock, traj); rec(G=grids[0], step=0)
    completed = True
    for gi, G in enumerate(grids):
        if gi:
            with clock: m[0] = m[0].refine(G)
        for c in range(0, KAN_STEPS, KAN_CHUNK):
            with clock:  # first chunk of each grid carries pykan's default grid updates (every 5 steps up to step 50)
                m[0].fit(fit_ds, opt="LBFGS", steps=KAN_CHUNK, update_grid=(c == 0), lr=1.0, log=KAN_CHUNK)
            rec(G=G, step=c + KAN_CHUNK)
            if not np.isfinite(traj[-1]["train"]) or clock.cpu >= cap: break
        if not np.isfinite(traj[-1]["train"]) or clock.cpu >= cap:
            completed = gi == len(grids) - 1 and traj[-1]["step"] == KAN_STEPS; break
    return dict(params_final=kan_params(m[0]), completed_schedule=completed, traj=traj)


def run_mlp(fn, opt, seed, cap):
    f, _, (depth, w) = FNS[fn]; data = make_split(f, seed); x, y = data[0], data[1]
    clock, traj = Clock(), []
    m = [make_mlp([2] + [w] * depth + [1], seed)]
    if opt == "lbfgs":
        o = torch.optim.LBFGS(m[0].parameters(), lr=1.0, history_size=10, line_search_fn="strong_wolfe",
                              tolerance_grad=1e-32, tolerance_change=1e-32)  # same settings as common.train_mlp / R2
    else:
        o = torch.optim.Adam(m[0].parameters(), lr=ADAM_LR)
    def closure():
        o.zero_grad(); l = torch.mean((m[0](x) - y) ** 2); l.backward(); return l
    rec = _recorder(m, data, clock, traj); rec(step=0)
    steps, flat, stalled = 0, 0, False
    while clock.cpu < cap:
        with clock:
            for _ in range(MLP_CHUNK[opt]):
                if opt == "lbfgs": o.step(closure)
                else: closure(); o.step()
        steps += MLP_CHUNK[opt]; rec(step=steps)
        tr, prev = traj[-1]["train"], traj[-2]["train"]
        if not np.isfinite(tr): break
        flat = flat + 1 if abs(prev - tr) <= 1e-9 * max(abs(prev), 1e-30) else 0
        if opt == "lbfgs" and flat >= 5: stalled = True; break  # LBFGS has stopped moving; later checkpoints would be identical
    return dict(depth=depth, width=w, params_final=mlp_params(m[0]), stalled=stalled, traj=traj)


def machine_info():
    e = env_info(); cpu = platform.processor() or platform.machine()
    try: cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration): pass
    e.update(cpu=cpu, cpu_count=os.cpu_count(), ram_gb=None, colab="COLAB_RELEASE_TAG" in os.environ)
    return e


def _job(fn, method, seed, cap, budgets, dtype, quiet):
    threads(1); torch.set_default_dtype(getattr(torch, dtype))
    logf = logger(f"h2_{fn}_{method}_seed{seed}")
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn if quiet else sys.stdout), contextlib.redirect_stderr(dn if quiet else sys.stderr):
        t0 = time.time()
        out = run_kan(fn, seed, cap) if method == "kan_lbfgs" else run_mlp(fn, method.split("_")[1], seed, cap)
        logf(f"{fn} {method} seed={seed} cpu={out['traj'][-1]['cpu']:.0f}s steps={out['traj'][-1]['step']} "
             f"val={out['traj'][-1]['val']:.3e} test={out['traj'][-1]['test']:.3e}")
    out.update(fn=fn, method=method, seed=seed, cap=cap, budgets=budgets, dtype=dtype, adam_lr=ADAM_LR,
               wall_seconds=time.time() - t0, env=machine_info())
    p = run_path(fn, method, seed); tmp = p + ".tmp"
    json.dump(out, open(tmp, "w")); os.replace(tmp, p)
    return fn, method, seed, out["wall_seconds"]


def cmd_run(a):
    global OUT
    if a.quick:
        OUT = os.environ["H2_OUT"] = os.path.join(RES, "h2_quick")
        seeds, fns, cap, budgets = [0], list(FNS), 6.0, [2, 4, 6]
    else:
        lo, hi = (int(v) for v in a.seeds.split("-")) if "-" in a.seeds else (int(a.seeds),) * 2
        seeds, fns, cap = list(range(lo, hi + 1)), a.fns.split(","), float(a.cap)
        budgets = [b for b in BUDGETS if b < cap] + [cap]
    os.makedirs(OUT, exist_ok=True)
    # seed-major (partial results stay usable); shuffled within a seed so CPU contention is spread evenly over methods
    rnd = random.Random(0); jobs = []
    for sd in seeds:
        block = [(fn, mth, sd) for fn in fns for mth in METHODS]; rnd.shuffle(block); jobs += block
    todo = [j for j in jobs if not os.path.exists(run_path(*j))]
    print(f"H2: {len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run, cap {cap:g} CPU-s each, "
          f"{a.workers} workers, {a.dtype} -> {OUT}", flush=True)
    t0, n = time.time(), 0
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_job, *j, cap, budgets, a.dtype, not a.verbose): j for j in todo}
        for fu in as_completed(futs):
            n += 1
            try:
                fn, mth, sd, sec = fu.result(); el = time.time() - t0
                print(f"[{n}/{len(todo)}] {fn} {mth} seed={sd} done in {sec / 60:.1f} min | elapsed {el / 60:.0f} min, "
                      f"ETA {el / n * (len(todo) - n) / 60:.0f} min", flush=True)
            except Exception as e:
                print(f"[{n}/{len(todo)}] FAILED {futs[fu]}: {e!r}", flush=True)
    print("finished; now run: python src/h2_equal_compute.py analyze", flush=True)


# ----------------------------------------------------------------------------------------------- analysis
COL = {"kan_lbfgs": "#257de0", "mlp_lbfgs": "#f47230", "mlp_adam": "#00b894"}   # categorical slots 1-3 (pass all-pairs)
LAB = {"kan_lbfgs": "KAN, LBFGS (paper recipe)", "mlp_lbfgs": "MLP, LBFGS", "mlp_adam": f"MLP, Adam lr {ADAM_LR:g}"}
FN_T = {"exp": "exp(sin(πx) + y²)", "xy": "x·y"}
INK, INK2 = "#1a1a1a", "#666666"


def at_budget(traj, B):
    """Checkpoint with the lowest validation RMSE among those reached within B CPU-seconds."""
    pts = [p for p in traj if p["cpu"] <= B + 1e-9 and np.isfinite(p["val"])] or traj[:1]
    return min(pts, key=lambda p: p["val"])


def load():
    runs = {}
    for f in glob.glob(os.path.join(OUT, "*_seed*.json")):
        j = json.load(open(f)); runs[(j["fn"], j["method"], j["seed"])] = j
    if not runs: sys.exit(f"no runs found in {OUT}")
    return runs


def per_seed(runs):
    import pandas as pd
    rows = []
    keys = sorted({(fn, sd) for fn, _, sd in runs})
    for fn, sd in keys:
        r = {m: runs.get((fn, m, sd)) for m in METHODS}
        if any(v is None for v in r.values()): continue
        cap = r["kan_lbfgs"]["cap"]
        for B in r["kan_lbfgs"]["budgets"]:
            k, ml, ma = (at_budget(r[m]["traj"], B) for m in METHODS)
            best, best_name = (ml, "lbfgs") if ml["val"] <= ma["val"] else (ma, "adam")
            rows.append(dict(fn=fn, seed=sd, B=B, is_cap=B == cap, kan_test=k["test"], kan_val=k["val"], kan_train=k["train"],
                             kan_G=k.get("G"), kan_G_reached=max([p.get("G", 0) for p in r["kan_lbfgs"]["traj"] if p["cpu"] <= B] or [0]),
                             mlp_lbfgs_test=ml["test"], mlp_adam_test=ma["test"], mlp_best_test=best["test"], mlp_best_opt=best_name,
                             g_lbfgs=np.log10(ml["test"] / k["test"]), g_best=np.log10(best["test"] / k["test"])))
    return pd.DataFrame(rows)


def stats(ps):
    from scipy.stats import wilcoxon
    out = {}
    for fn, d in ps.groupby("fn"):
        cap = d.B.max(); full = d[d.B == cap].set_index("seed"); ref = full.g_lbfgs
        o = dict(n_seeds=len(full), cap=float(cap), ref_gap_median=float(ref.median()),
                 kan_failed_seeds=sorted(full.index[full.kan_train > 0.05].tolist()))
        parts = {"H2a_adam_full_budget": full.g_best}
        for B in sorted(d.B.unique()):
            if B < cap: parts[f"H2b_equal_compute_B{B:g}"] = d[d.B == B].set_index("seed").g_best
        for name, g in parts.items():
            g = g.reindex(ref.index)
            p = dict(gap_median=float(g.median()))
            if ref.median() > 0:
                p["closed_fraction"] = float(1 - g.median() / ref.median())
                try: p["wilcoxon_p"] = float(wilcoxon(g.values, ref.values, alternative="less", zero_method="zsplit").pvalue)
                except ValueError as e: p["wilcoxon_p"], p["note"] = float("nan"), str(e)
                p["holds"] = bool(p["closed_fraction"] >= 0.5 and p["wilcoxon_p"] < 0.05)
            else:
                p["closed_fraction"], p["wilcoxon_p"], p["holds"], p["note"] = float("nan"), float("nan"), False, "no KAN advantage in the reference comparison"
            o[name] = p
        main = f"H2b_equal_compute_B{MAIN_B:g}" if f"H2b_equal_compute_B{MAIN_B:g}" in o else next((k for k in o if k.startswith("H2b")), None)
        o["main_parts"] = dict(H2a=o["H2a_adam_full_budget"]["holds"], H2b=bool(main and o[main]["holds"]), H2b_budget_key=main)
        o["holds"] = o["main_parts"]["H2a"] or o["main_parts"]["H2b"]
        out[fn] = o
    nh = sum(o["holds"] for o in out.values())
    out["verdict"] = dict(overall="Supported" if nh == len(out) else ("Partially supported" if nh else "Not supported"),
                          rule="a part holds on a target if the median gap closes by >=50% vs the paper-style reference and a "
                               "one-sided paired Wilcoxon gives p<0.05; H2 holds on a target if H2a (Adam) or H2b (B=30 CPU-s) holds")
    return out


def table(ps):
    import pandas as pd
    rows = []
    for (fn, B), d in ps.groupby(["fn", "B"]):
        rows.append(dict(fn=fn, budget_cpu_s=B, n=len(d), kan_test_median=d.kan_test.median(), kan_G_reached_median=d.kan_G_reached.median(),
                         mlp_lbfgs_test_median=d.mlp_lbfgs_test.median(), mlp_adam_test_median=d.mlp_adam_test.median(),
                         mlp_best_test_median=d.mlp_best_test.median(), adam_chosen=f"{int((d.mlp_best_opt == 'adam').sum())}/{len(d)}",
                         gap_best_median=d.g_best.median(), gap_lbfgs_median=d.g_lbfgs.median(),
                         kan_wins=f"{int((d.g_best > 0).sum())}/{len(d)}"))
    return pd.DataFrame(rows)


def _style(ax):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9); ax.grid(alpha=.25, lw=.6)


def figures(runs, ps):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker as tk
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.titlesize": 10, "axes.titleweight": "bold"})
    fns = sorted(ps.fn.unique()); cap = max(r["cap"] for r in runs.values()); ts = np.logspace(-1, np.log10(cap), 80)
    # Fig 1: anytime curves (median over seeds of the best-validation checkpoint's test RMSE)
    fig, axs = plt.subplots(1, len(fns), figsize=(3.6 * len(fns), 3.2), squeeze=False); axs = axs[0]
    for ax, fn in zip(axs, fns):
        for m in METHODS:
            rr = [r for (f, mm, _), r in runs.items() if f == fn and mm == m]
            if not rr: continue
            A = np.array([[at_budget(r["traj"], t)["test"] for t in ts] for r in rr])
            ax.plot(ts, np.median(A, 0), color=COL[m], lw=2, label=f"{LAB[m]}")
            ax.fill_between(ts, np.quantile(A, .25, 0), np.quantile(A, .75, 0), color=COL[m], alpha=.15, lw=0)
        for B in sorted(ps.B.unique())[:-1]: ax.axvline(B, color="#bbbbbb", lw=.8, ls=":", zorder=0)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(ts[0], cap); ax.set_xlabel("training CPU-seconds (1 thread)")
        ax.set_title(FN_T.get(fn, fn), loc="left", color=INK); ax.yaxis.set_minor_formatter(tk.NullFormatter()); _style(ax)
    axs[0].set_ylabel("test RMSE (median, IQR band)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(f"{FIG}/h2_curves.png", dpi=200); plt.close(fig)
    # Fig 2: per-seed gap vs budget (MLP-best), reference = paper-style gap at the full budget
    fig, axs = plt.subplots(1, len(fns), figsize=(3.6 * len(fns), 3.2), squeeze=False, sharey=True); axs = axs[0]
    rng = np.random.default_rng(0)
    for ax, fn in zip(axs, fns):
        d = ps[ps.fn == fn]; Bs = sorted(d.B.unique())
        for i, B in enumerate(Bs):
            v = d[d.B == B].g_best.values
            ax.scatter(i + rng.uniform(-.15, .15, len(v)), v, s=26, color=COL["mlp_adam"], edgecolor="white", lw=.8, zorder=3)
            ax.plot([i - .28, i + .28], [np.median(v)] * 2, color=INK, lw=2, zorder=4)
        ref = d[d.B == Bs[-1]].g_lbfgs.median()
        ax.axhline(ref, color=COL["mlp_lbfgs"], lw=1.4, ls="--", zorder=2)
        ax.text(len(Bs) - .5, ref, "reference: LBFGS vs LBFGS,\nfull budget", color=INK2, fontsize=7.5, ha="right", va="bottom")
        ax.axhline(0, color=INK2, lw=.8, zorder=1)
        ax.set_xticks(range(len(Bs))); ax.set_xticklabels([f"{b:g}" for b in Bs]); ax.set_xlabel("compute budget (CPU-seconds)")
        ax.set_title(FN_T.get(fn, fn), loc="left", color=INK); _style(ax)
    axs[0].set_ylabel("log10(MLP / KAN test RMSE)\n>0: KAN better")
    fig.text(0.99, 0.01, "dots: seeds (MLP = best of LBFGS/Adam on validation) · bar: median", ha="right", va="bottom", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(f"{FIG}/h2_gap.png", dpi=200); plt.close(fig)


def markdown(t, st):
    e = lambda v: f"{v:.2e}"
    L = ["| target | budget (CPU-s) | KAN test | KAN G reached | MLP-LBFGS test | MLP-Adam test | MLP-best test | Adam chosen | gap log10(MLP/KAN) | KAN wins |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        L.append(f"| {r.fn} | {r.budget_cpu_s:g} | {e(r.kan_test_median)} | {r.kan_G_reached_median:g} | {e(r.mlp_lbfgs_test_median)} | "
                 f"{e(r.mlp_adam_test_median)} | {e(r.mlp_best_test_median)} | {r.adam_chosen} | {r.gap_best_median:+.2f} | {r.kan_wins} |")
    L.append("")
    for fn, o in st.items():
        if fn == "verdict": continue
        L.append(f"- **{fn}**: reference gap (LBFGS vs LBFGS, full budget) = {o['ref_gap_median']:+.2f}; KAN runs with train RMSE > 0.05: {o['kan_failed_seeds'] or 'none'}")
        for k, p in o.items():
            if k.startswith("H2"):
                L.append(f"  - {k}: gap {p['gap_median']:+.2f}, closed {p['closed_fraction']:.0%}, Wilcoxon p = {p['wilcoxon_p']:.3g} -> {'holds' if p['holds'] else 'does not hold'}"
                         + (f" ({p['note']})" if p.get("note") else ""))
    L.append(f"- **Verdict: {st['verdict']['overall']}** ({st['verdict']['rule']})")
    return "\n".join(L)


def cmd_analyze(_):
    runs = load(); ps = per_seed(runs)
    ps.to_csv(f"{RES}/h2_per_seed.csv", index=False)
    t = table(ps); t.to_csv(f"{RES}/h2_table.csv", index=False)
    st = stats(ps); json.dump(st, open(f"{RES}/h2_stats.json", "w"), indent=1)
    figures(runs, ps)
    txt = markdown(t, st); open(f"{RES}/h2_summary.md", "w", encoding="utf-8").write(txt + "\n"); print(txt)
    print("\nwrote results/h2_per_seed.csv, h2_table.csv, h2_stats.json, h2_summary.md, figures/h2_curves.png, figures/h2_gap.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--seeds", default="0-9"); r.add_argument("--fns", default="exp,xy")
    r.add_argument("--cap", type=float, default=CAP); r.add_argument("--workers", type=int, default=2)
    r.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    r.add_argument("--quick", action="store_true"); r.add_argument("--verbose", action="store_true")
    sp.add_parser("analyze")
    a = p.parse_args()
    {"run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)
