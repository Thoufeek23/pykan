"""H1 (final report): label noise vs KAN grid size and the KAN-MLP gap.

Hypothesis: adding label noise shrinks the best grid size G* and reduces KAN's advantage over MLPs.

usage (from reproduction/):
  python src/h1_label_noise.py run      [--seeds 0-9] [--sigmas 0,0.01,0.05,0.1] [--grids 3,5,10,20,50,100] [--workers 2]
  python src/h1_label_noise.py run --quick          # smoke test: 1 seed, 1 sigma, few grids/steps (~2 min)
  python src/h1_label_noise.py analyze

Protocol (fixed before running; see RESULTS.md):
  target   f(x,y) = exp(sin(pi x) + y^2), x,y in [-1,1].
  data     1000 labelled points split 800 train / 200 validation; 1000 clean test points.
  noise    y_noisy = y + sigma * eps, eps ~ N(0,1), added to train AND validation labels (model selection
           never sees clean labels). The same eps is reused across sigmas for a seed, so runs are paired.
  KAN      [2,1,1], k=3, grid extension over --grids, 200 LBFGS steps per grid, update_grid=True (R1 recipe), float32.
           G* = argmin validation RMSE; we report the clean-test RMSE at G*.
  MLP      depth 4, width in {10, 28} (the two best R2 shapes on this target), SiLU, 1800 LBFGS steps.
           Width and checkpoint (every 50 steps) are chosen by validation RMSE, so the MLP gets the same
           validation-based selection as the KAN.
  seeds    10 (0-9); a seed sets the data, the noise draw and the initialisation.
  primary  median over seeds (robust to the occasional KAN seed that never leaves a bad local minimum).
  tests    Spearman(sigma, G*) < 0; Spearman(sigma, log KAN/MLP) > 0;
           one-sided paired Wilcoxon, sigma=0.1 vs sigma=0, on G* (less) and on log KAN/MLP (greater).

Raw per-run JSON goes to $H1_OUT (default results/h1_runs). Point H1_OUT at Google Drive on Colab so runs
survive a disconnect; finished runs are skipped on restart.
"""
import sys, os, glob, copy, argparse, contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from common import *

SIGMAS = [0.0, 0.01, 0.05, 0.1]
SEEDS_H1 = list(range(10))
GRIDS_H1 = [3, 5, 10, 20, 50, 100]   # G>=500 diverged in R1 and costs ~45 min/run; G=200 was already past the optimum
KAN_STEPS = 200
MLP_DEPTH, MLP_WIDTHS, MLP_STEPS, MLP_EVAL = 4, [10, 28], 1800, 50
N_TRAIN, N_VAL = 800, 200
OUT = os.environ.get("H1_OUT", os.path.join(RES, "h1_runs"))


def run_path(model, sigma, seed): return os.path.join(OUT, f"{model}_s{sigma}_seed{seed}.json")


def make_split(seed, sigma):
    """800 noisy train / 200 noisy validation / 1000 clean test. Same split and same eps for every sigma."""
    ds = make_ds(F_EXP, seed=seed)  # clean labels; noise added here so train and val share one draw
    g = torch.Generator().manual_seed(1000 + seed)
    perm = torch.randperm(N_TRAIN + N_VAL, generator=g)
    eps = torch.randn(ds["train_label"].shape, generator=g)
    y = ds["train_label"] + sigma * eps
    tr, va = perm[:N_TRAIN], perm[N_TRAIN:]
    fit_ds = dict(train_input=ds["train_input"][tr], train_label=y[tr],
                  test_input=ds["train_input"][va], test_label=y[va])  # pykan logs "test" = our validation set
    return fit_ds, ds["test_input"], ds["test_label"]


def _finite(v): return v if np.isfinite(v) else float("inf")


def run_kan(sigma, seed, grids=GRIDS_H1, steps=KAN_STEPS):
    log = logger(f"h1_kan_s{sigma}_seed{seed}")
    d, xte, yte = make_split(seed, sigma)
    m = KAN(width=[2, 1, 1], grid=grids[0], k=3, seed=seed, auto_save=False, device=DEVICE)
    rows = []
    for gi, G in enumerate(grids):
        if gi: m = m.refine(G)
        t0 = time.time()
        m.fit(d, opt="LBFGS", steps=steps, update_grid=True, lr=1.0)
        dt = time.time() - t0
        with torch.no_grad():
            r = dict(G=G, params=kan_params(m),
                     train_rmse=rmse(m(d["train_input"]), d["train_label"]),
                     val_rmse=rmse(m(d["test_input"]), d["test_label"]),
                     test_rmse=rmse(m(xte), yte), test_rmse_median=median_rmse(m(xte), yte), seconds=dt)
        rows.append(r)
        log(f"KAN sigma={sigma} seed={seed} G={G} train={r['train_rmse']:.3e} val={r['val_rmse']:.3e} test={r['test_rmse']:.3e} {dt:.0f}s")
    return dict(model="kan", sigma=sigma, seed=seed, grids=grids, steps=steps, per_grid=rows)


def run_mlp(sigma, seed, steps=MLP_STEPS, widths=MLP_WIDTHS):
    log = logger(f"h1_mlp_s{sigma}_seed{seed}")
    d, xte, yte = make_split(seed, sigma)
    x, y, xv, yv = d["train_input"], d["train_label"], d["test_input"], d["test_label"]
    cands = []
    for w in widths:
        m = make_mlp([2] + [w] * MLP_DEPTH + [1], seed)
        o = torch.optim.LBFGS(m.parameters(), lr=1.0, history_size=10, line_search_fn="strong_wolfe",
                              tolerance_grad=1e-32, tolerance_change=1e-32)  # same settings as common.train_mlp
        def closure():
            o.zero_grad(); l = torch.mean((m(x) - y) ** 2); l.backward(); return l
        best_val, best_state, best_step, t0 = float("inf"), copy.deepcopy(m.state_dict()), 0, time.time()
        for s in range(1, steps + 1):
            loss = o.step(closure)
            if not torch.isfinite(loss): break
            if s % MLP_EVAL == 0 or s == steps:
                with torch.no_grad(): v = _finite(rmse(m(xv), yv))
                if v < best_val: best_val, best_state, best_step = v, copy.deepcopy(m.state_dict()), s
        with torch.no_grad(): test_final = rmse(m(xte), yte)
        m.load_state_dict(best_state)
        with torch.no_grad():
            c = dict(width=w, params=mlp_params(m), best_step=best_step, val_rmse=best_val,
                     train_rmse=rmse(m(x), y), test_rmse=rmse(m(xte), yte),
                     test_rmse_median=median_rmse(m(xte), yte), test_rmse_final_step=test_final, seconds=time.time() - t0)
        cands.append(c)
        log(f"MLP sigma={sigma} seed={seed} w={w} step*={best_step} val={c['val_rmse']:.3e} test={c['test_rmse']:.3e} {c['seconds']:.0f}s")
    chosen = min(cands, key=lambda c: c["val_rmse"])
    return dict(model="mlp", sigma=sigma, seed=seed, steps=steps, candidates=cands, chosen=chosen)


def machine_info():
    """common.env_info() hard-codes the laptop CPU; detect the real one (Colab VMs differ)."""
    e = env_info(); cpu = platform.processor() or platform.machine()
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    e.update(cpu=cpu, cpu_count=os.cpu_count(), ram_gb=None, colab="COLAB_RELEASE_TAG" in os.environ)
    return e


def _job(model, sigma, seed, grids, kan_steps, mlp_steps, quiet):
    threads(1)
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn if quiet else sys.stdout), contextlib.redirect_stderr(dn if quiet else sys.stderr):
        t0 = time.time()
        out = run_kan(sigma, seed, grids, kan_steps) if model == "kan" else run_mlp(sigma, seed, mlp_steps)
    out["wall_seconds"] = time.time() - t0
    out["env"] = machine_info()
    p = run_path(model, sigma, seed); tmp = p + ".tmp"
    json.dump(out, open(tmp, "w"), indent=1); os.replace(tmp, p)  # atomic: a half-written file never counts as done
    return model, sigma, seed, out["wall_seconds"]


def cmd_run(a):
    global OUT
    if a.quick:
        OUT = os.environ["H1_OUT"] = os.path.join(RES, "h1_quick")
        seeds, sigmas, grids, ks, ms = [0], [0.05], [3, 5, 10], 20, 100
    else:
        lo, hi = (int(v) for v in a.seeds.split("-")) if "-" in a.seeds else (int(a.seeds), int(a.seeds))
        seeds, sigmas, grids = list(range(lo, hi + 1)), [float(s) for s in a.sigmas.split(",")], [int(g) for g in a.grids.split(",")]
        ks, ms = a.kan_steps, a.mlp_steps
    os.makedirs(OUT, exist_ok=True)
    # seed-major order: after each seed finishes you have a complete sigma sweep, so partial results are usable
    jobs = [(mdl, s, sd) for sd in seeds for s in sigmas for mdl in ("kan", "mlp")]
    todo = [j for j in jobs if not os.path.exists(run_path(*j))]
    print(f"H1: {len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run, {a.workers} workers -> {OUT}", flush=True)
    t0, n = time.time(), 0
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_job, *j, grids, ks, ms, not a.verbose): j for j in todo}
        for f in as_completed(futs):
            n += 1
            try:
                mdl, s, sd, sec = f.result()
                el = time.time() - t0; eta = el / n * (len(todo) - n)
                print(f"[{n}/{len(todo)}] {mdl} sigma={s} seed={sd} done in {sec / 60:.1f} min | elapsed {el / 60:.0f} min, ETA {eta / 60:.0f} min", flush=True)
            except Exception as e:
                print(f"[{n}/{len(todo)}] FAILED {futs[f]}: {e!r}", flush=True)
    print("finished; now run: python src/h1_label_noise.py analyze", flush=True)


# ----------------------------------------------------------------------------------------------- analysis
SIG_COLORS = {0.0: "#84b9f3", 0.01: "#338ced", 0.05: "#1b64be", 0.1: "#0e3d7e"}  # one-hue ordinal ramp (light -> dark = more noise)
SIG_MARKERS = {0.0: "o", 0.01: "s", 0.05: "^", 0.1: "D"}
KAN_C, MLP_C, INK, INK2 = "#257de0", "#f47230", "#1a1a1a", "#666666"


def load():
    import pandas as pd
    kr, mr = [], []
    for f in glob.glob(os.path.join(OUT, "kan_*.json")):
        j = json.load(open(f)); kr += [dict(sigma=j["sigma"], seed=j["seed"], **r) for r in j["per_grid"]]
    for f in glob.glob(os.path.join(OUT, "mlp_*.json")):
        j = json.load(open(f)); mr.append(dict(sigma=j["sigma"], seed=j["seed"], **j["chosen"]))
    if not kr or not mr: sys.exit(f"no runs found in {OUT}")
    return pd.DataFrame(kr), pd.DataFrame(mr)


def per_seed(kd, md):
    import pandas as pd
    rows = []
    for (s, sd), g in kd.groupby(["sigma", "seed"]):
        mm = md[(md.sigma == s) & (md.seed == sd)]
        if mm.empty: continue
        g = g.assign(v=g.val_rmse.map(_finite), t=g.test_rmse.map(_finite)).sort_values("G")
        sel, orc = g.loc[g.v.idxmin()], g.loc[g.t.idxmin()]
        mlp = mm.iloc[0]
        rows.append(dict(sigma=s, seed=sd, G_star=int(sel.G), kan_val=sel.val_rmse, kan_test=sel.test_rmse,
                         kan_test_median_err=sel.test_rmse_median, kan_train=sel.train_rmse,
                         G_oracle=int(orc.G), kan_test_oracle=orc.test_rmse,
                         mlp_width=int(mlp.width), mlp_params=int(mlp.params), mlp_val=mlp.val_rmse, mlp_test=mlp.test_rmse,
                         ratio=sel.test_rmse / mlp.test_rmse, ratio_oracle=orc.test_rmse / mlp.test_rmse))
    return pd.DataFrame(rows).sort_values(["sigma", "seed"])


def stats(ps):
    from scipy.stats import spearmanr, wilcoxon
    out = {}
    r = spearmanr(ps.sigma, ps.G_star); out["spearman_sigma_Gstar"] = dict(rho=float(r.statistic), p=float(r.pvalue), n=len(ps))
    r = spearmanr(ps.sigma, np.log(ps.ratio)); out["spearman_sigma_logratio"] = dict(rho=float(r.statistic), p=float(r.pvalue), n=len(ps))
    lo, hi = ps.sigma.min(), ps.sigma.max()
    a = ps[ps.sigma == lo].set_index("seed"); b = ps[ps.sigma == hi].set_index("seed"); common_ = a.index.intersection(b.index)
    for key, col, alt in (("wilcoxon_Gstar_hi_lt_lo", "G_star", "less"), ("wilcoxon_logratio_hi_gt_lo", "ratio", "greater")):
        x = b.loc[common_, col].astype(float).values; y = a.loc[common_, col].astype(float).values
        if col == "ratio": x, y = np.log(x), np.log(y)
        try:
            w = wilcoxon(x, y, alternative=alt, zero_method="zsplit"); out[key] = dict(stat=float(w.statistic), p=float(w.pvalue), n=len(common_), sigma_lo=lo, sigma_hi=hi)
        except ValueError as e:
            out[key] = dict(error=str(e), n=len(common_))
    sig = lambda k, sign: k in out and "p" in out[k] and out[k]["p"] < 0.05 and (sign * out[k].get("rho", 1) > 0)
    a1 = sig("spearman_sigma_Gstar", -1) and sig("wilcoxon_Gstar_hi_lt_lo", 1)
    a2 = sig("spearman_sigma_logratio", 1) and sig("wilcoxon_logratio_hi_gt_lo", 1)
    out["verdict"] = dict(H1a_Gstar_shrinks=bool(a1), H1b_gap_shrinks=bool(a2),
                          overall="Supported" if a1 and a2 else ("Partially supported" if a1 or a2 else "Not supported"),
                          rule="each part needs both its Spearman and its Wilcoxon test at p<0.05 in the predicted direction")
    return out


def table(ps):
    import pandas as pd
    q = lambda s, p: float(np.quantile(s, p))
    rows = []
    for s, g in ps.groupby("sigma"):
        rows.append(dict(sigma=s, n_seeds=len(g),
                         G_star_median=float(g.G_star.median()), G_star_IQR=f"{q(g.G_star, .25):g}-{q(g.G_star, .75):g}",
                         G_star_counts=" ".join(f"{G}:{c}" for G, c in sorted(g.G_star.value_counts().items())),
                         kan_test_median=float(g.kan_test.median()), mlp_test_median=float(g.mlp_test.median()),
                         ratio_median=float(g.ratio.median()), ratio_geomean=float(np.exp(np.log(g.ratio).mean())),
                         kan_wins=f"{int((g.ratio < 1).sum())}/{len(g)}",
                         ratio_oracle_median=float(g.ratio_oracle.median()), G_oracle_median=float(g.G_oracle.median()),
                         mlp_width_counts=" ".join(f"w{w}:{c}" for w, c in sorted(g.mlp_width.value_counts().items()))))
    return pd.DataFrame(rows)


def _style(ax):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9); ax.grid(alpha=.25, which="major", lw=.6)
    ax.xaxis.label.set_color(INK); ax.yaxis.label.set_color(INK)


def figures(kd, md, ps):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.titlesize": 10, "axes.titleweight": "bold"})
    sigmas = sorted(ps.sigma.unique())
    # Fig 1: median validation / clean-test RMSE vs G per sigma (dotted = median MLP test RMSE)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True)
    for s in sigmas:
        g = kd[kd.sigma == s].groupby("G")[["val_rmse", "test_rmse"]].median()
        for ax, col in zip(axs, ("val_rmse", "test_rmse")):
            ax.plot(g.index, g[col], marker=SIG_MARKERS.get(s, "o"), ms=5, lw=2, color=SIG_COLORS.get(s, KAN_C), label=f"σ = {s:g}")
        axs[1].axhline(ps[ps.sigma == s].mlp_test.median(), color=SIG_COLORS.get(s, KAN_C), ls=":", lw=1.4)
    G_ticks = sorted(kd.G.unique())
    for ax, t in zip(axs, ("Validation RMSE (noisy labels)", "Test RMSE (clean labels)")):
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("grid size G"); ax.set_title(t, loc="left", color=INK)
        ax.set_xticks(G_ticks); ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); _style(ax)
    axs[0].set_ylabel("RMSE (median over seeds)")
    axs[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    axs[1].plot([], [], color=INK2, ls=":", lw=1.4, label="MLP, same σ")
    axs[1].legend(handles=axs[1].get_lines()[-1:], frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{FIG}/h1_rmse_vs_G.png", dpi=200); plt.close(fig)
    # Fig 2: per-seed G* and KAN/MLP ratio vs sigma (dots = seeds, bar = median)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    rng = np.random.default_rng(0); xs = {s: i for i, s in enumerate(sigmas)}
    for ax, col, ttl in ((axs[0], "G_star", "Selected grid size G*"), (axs[1], "ratio", "KAN / MLP test RMSE (<1: KAN better)")):
        for s in sigmas:
            v = ps[ps.sigma == s][col].values; x = xs[s] + rng.uniform(-.15, .15, len(v))
            ax.scatter(x, v, s=28, color=SIG_COLORS.get(s, KAN_C), marker=SIG_MARKERS.get(s, "o"), edgecolor="white", lw=.8, zorder=3)
            ax.plot([xs[s] - .28, xs[s] + .28], [np.median(v)] * 2, color=INK, lw=2, zorder=4)
        ax.set_xticks(range(len(sigmas))); ax.set_xticklabels([f"{s:g}" for s in sigmas]); ax.set_xlabel("label noise σ")
        ax.set_yscale("log"); ax.set_title(ttl, loc="left", color=INK); _style(ax)
    axs[0].set_yticks(sorted(kd.G.unique())); axs[0].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); axs[0].minorticks_off()
    axs[1].axhline(1, color=INK2, lw=1, ls="--", zorder=1); axs[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.text(0.99, 0.01, "dots: seeds · bar: median", ha="right", va="bottom", fontsize=8, color=INK2)
    fig.tight_layout(); fig.savefig(f"{FIG}/h1_summary.png", dpi=200); plt.close(fig)


def markdown(t, st):
    f = lambda v: f"{v:.2e}"
    L = ["| σ | seeds | median G* (IQR) | KAN test RMSE | MLP test RMSE | KAN/MLP (median) | KAN wins | oracle KAN/MLP |", "|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        L.append(f"| {r.sigma:g} | {r.n_seeds} | {r.G_star_median:g} ({r.G_star_IQR}) | {f(r.kan_test_median)} | {f(r.mlp_test_median)} | "
                 f"{r.ratio_median:.2f} | {r.kan_wins} | {r.ratio_oracle_median:.2f} |")
    s1, s2 = st["spearman_sigma_Gstar"], st["spearman_sigma_logratio"]
    w1, w2 = st["wilcoxon_Gstar_hi_lt_lo"], st["wilcoxon_logratio_hi_gt_lo"]
    pw = lambda w: f"p = {w['p']:.3g}" if "p" in w else f"n/a ({w.get('error')})"
    L += ["", f"- Spearman(σ, G*): ρ = {s1['rho']:.2f}, p = {s1['p']:.3g} (n = {s1['n']})",
          f"- Spearman(σ, log KAN/MLP): ρ = {s2['rho']:.2f}, p = {s2['p']:.3g}",
          f"- Wilcoxon σ={w1.get('sigma_hi', '?'):g} vs σ={w1.get('sigma_lo', '?'):g}, G* smaller: {pw(w1)}; KAN/MLP larger: {pw(w2)}",
          f"- **Verdict: {st['verdict']['overall']}** (H1a G* shrinks: {st['verdict']['H1a_Gstar_shrinks']}, "
          f"H1b gap shrinks: {st['verdict']['H1b_gap_shrinks']}; rule: {st['verdict']['rule']})"]
    return "\n".join(L)


def cmd_analyze(_):
    kd, md = load(); ps = per_seed(kd, md)
    kd.to_csv(f"{RES}/h1_kan_all.csv", index=False); md.to_csv(f"{RES}/h1_mlp_all.csv", index=False)
    ps.to_csv(f"{RES}/h1_per_seed.csv", index=False)
    t = table(ps); t.to_csv(f"{RES}/h1_table.csv", index=False)
    st = stats(ps); json.dump(st, open(f"{RES}/h1_stats.json", "w"), indent=1)
    figures(kd, md, ps)
    md_txt = markdown(t, st); open(f"{RES}/h1_summary.md", "w", encoding="utf-8").write(md_txt + "\n")
    print(md_txt)
    print(f"\nwrote results/h1_*.csv, h1_stats.json, h1_summary.md, figures/h1_rmse_vs_G.png, figures/h1_summary.png")


FAIL_MARGIN = 0.05  # post hoc: a KAN run "failed to optimise" if train RMSE at G* > sigma + 0.05 (cannot even fit the noisy labels)


def cmd_explore(_):
    """EXPLORATORY (added after seeing the results, not pre-registered): separate KAN optimisation failures from noise effects.
    Reads the same run JSONs; writes h1_converged_* files and figures/h1_summary_marked.png. The primary verdict stays in h1_stats.json."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
    kd, md = load(); ps = per_seed(kd, md)
    ps["failed"] = ps.kan_train > ps.sigma + FAIL_MARGIN
    fail_seeds = {s: sorted(g[g.failed].seed.tolist()) for s, g in ps.groupby("sigma")}
    ok = ps[~ps.failed]
    t = table(ok); t.to_csv(f"{RES}/h1_converged_table.csv", index=False)
    st = stats(ok); st["failed_seeds_per_sigma"] = {str(k): v for k, v in fail_seeds.items()}
    st["rule"] = f"run excluded if KAN train RMSE at G* > sigma + {FAIL_MARGIN} (post hoc, exploratory)"
    json.dump(st, open(f"{RES}/h1_converged_stats.json", "w"), indent=1)
    md_txt = ("**Exploratory (post hoc): converged KAN runs only.** " + st["rule"] + ". Failed seeds per σ: "
              + "; ".join(f"σ={k}: {v}" for k, v in st["failed_seeds_per_sigma"].items()) + "\n\n" + markdown(t, st))
    open(f"{RES}/h1_converged.md", "w", encoding="utf-8").write(md_txt + "\n"); print(md_txt)
    # figure: same layout as h1_summary.png, failed runs hollow grey, median bar over converged runs only
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.titlesize": 10, "axes.titleweight": "bold"})
    sigmas = sorted(ps.sigma.unique()); xs = {s: i for i, s in enumerate(sigmas)}; rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for ax, col, ttl in ((axs[0], "G_star", "Selected grid size G*"), (axs[1], "ratio", "KAN / MLP test RMSE (<1: KAN better)")):
        for s in sigmas:
            g = ps[ps.sigma == s]; x = xs[s] + rng.uniform(-.15, .15, len(g)); f = g.failed.values
            ax.scatter(x[~f], g[col].values[~f], s=30, color=SIG_COLORS.get(s, KAN_C), marker=SIG_MARKERS.get(s, "o"), edgecolor="white", lw=.8, zorder=3)
            ax.scatter(x[f], g[col].values[f], s=30, facecolor="none", edgecolor="#9c9c9c", marker=SIG_MARKERS.get(s, "o"), lw=1.1, zorder=2)
            ax.plot([xs[s] - .28, xs[s] + .28], [np.median(g[col].values[~f])] * 2, color=INK, lw=2, zorder=4)
        ax.set_xticks(range(len(sigmas))); ax.set_xticklabels([f"{s:g}" for s in sigmas]); ax.set_xlabel("label noise σ")
        ax.set_yscale("log"); ax.set_title(ttl, loc="left", color=INK); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); _style(ax)
    axs[0].set_yticks(sorted(kd.G.unique())); axs[0].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); axs[0].minorticks_off()
    axs[1].axhline(1, color=INK2, lw=1, ls="--", zorder=1)
    h = [plt.Line2D([], [], marker="o", ls="", color=KAN_C, mec="white", label="converged KAN run"),
         plt.Line2D([], [], marker="o", ls="", mfc="none", mec="#9c9c9c", label="failed KAN run (train RMSE > σ+0.05)"),
         plt.Line2D([], [], color=INK, lw=2, label="median of converged runs")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(f"{FIG}/h1_summary_marked.png", dpi=200); plt.close(fig)
    print("wrote results/h1_converged_table.csv, h1_converged_stats.json, h1_converged.md, figures/h1_summary_marked.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--seeds", default="0-9"); r.add_argument("--sigmas", default=",".join(map(str, SIGMAS)))
    r.add_argument("--grids", default=",".join(map(str, GRIDS_H1))); r.add_argument("--workers", type=int, default=2)
    r.add_argument("--kan-steps", type=int, default=KAN_STEPS); r.add_argument("--mlp-steps", type=int, default=MLP_STEPS)
    r.add_argument("--quick", action="store_true"); r.add_argument("--verbose", action="store_true")
    sp.add_parser("analyze"); sp.add_parser("explore")
    a = p.parse_args()
    {"run": cmd_run, "analyze": cmd_analyze, "explore": cmd_explore}[a.cmd](a)
