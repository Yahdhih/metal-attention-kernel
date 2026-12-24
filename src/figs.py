"""Figures and LaTeX tables, built from ../results (run from src/)."""
from util import *
d = load("../results/perf.json"); N = dict(mlx="MLX fused", naive="composed", v0="v0", v1="v1", v2="v2", v3="v3", v4="v4"); f, a = plt.subplots(1, 3, figsize=(7.4, 2.6)); g = lambda D, T, n: [x for x in d["runs"] if (x["D"], x["T"], x["name"]) == (D, T, n)]
col = dict(mlx="k", naive=C["grey"], v0=C["red"], v1=C["orange"], v2=C["blue"], v3="#C9A227", v4=C["green"])
for ax, D in zip(a, (64, 128)):
    for n in N: X = g(D, "f32", n); ax.loglog([x["L"] for x in X], [x["gflops"] for x in X], "o-", ms=3.5, color=col[n], label=N[n])
    ax.axhline(d["gemm"]["f32"], ls=":", color="k", lw=1); ax.set(xlabel="sequence length $L$", title=f"$D={D}$"); ax.set_xticks([256, 1024, 4096], ["256", "1024", "4096"]); ax.minorticks_off()
for n in ("mlx", "naive", "v4"): X = g(64, "f32", n); a[2].loglog([x["L"] for x in X], [max(x["mb"], .1) for x in X], "o-", ms=3.5, color=col[n], label=N[n])
a[0].set_ylabel("GFLOP/s"); a[2].set(xlabel="$L$", ylabel="peak extra memory (MB)", title="$D=64$"); a[2].set_xticks([256, 1024, 4096], ["256", "1024", "4096"]); a[2].minorticks_off(); a[0].legend(fontsize=5.5, ncol=2); f.tight_layout(); save(f, "../figures/perf.pdf")
V = {(x["D"], x["T"], x["L"], x["name"]): x["ms"] for x in d["runs"]}; table("../results/perf.tex", ["$D$", "type", "$L$"] + list(N.values()), [[D, dict(f32="32 bits", f16="16 bits")[T], L] + [f"{V[D, T, L, n]:.2f}" if (D, T, L, n) in V else "--" for n in N] for D in (64, 128) for T in ("f32", "f16") for L in (512, 1024, 2048, 4096)], "rlrrrrrrrr"); print([(x["L"], x["name"], x["mb"]) for x in g(64, "f32", "mlx") + g(64, "f32", "v4") + g(64, "f32", "naive")])
