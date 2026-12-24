from kern import *
def t_(f, reps=7): mx.eval(f()); return timed(lambda: mx.eval(f()), reps)[0]
out = []
for D, H in ((64, 16), (128, 8)):
    for T, tn in ((mx.float32, "f32"), (mx.float16, "f16")):
        for L in (256, 512, 1024, 2048, 4096):
            q, k, v = (mx.random.normal((H, L, D)).astype(T) for _ in range(3)); mx.eval(q, k, v); fl = 4 * H * D * L * (L + 1) / 2
            for n in ("mlx", "naive", "v0", "v1", "v2", "v3", "v4"):
                if n in ("v0", "v1", "v3") and L > 2048: continue
                b = min(((t_(lambda: attn(n, q, k, v, TK, NSG)), TK, NSG) for TK in (32, 64) for NSG in (2, 4)), default=None) if n in ("v2", "v3", "v4") else (t_(lambda: attn(n, q, k, v)), 0, 0)
                mx.reset_peak_memory(); m0 = mx.get_active_memory(); mx.eval(attn(n, q, k, v)); out.append(dict(D=D, H=H, T=tn, L=L, name=n, ms=1e3 * b[0], gflops=fl / b[0] / 1e9, TK=b[1], NSG=b[2], mb=(mx.get_peak_memory() - m0) / 1e6))
            print(D, tn, L, {o["name"]: (round(o["ms"], 2), round(o["gflops"])) for o in out if (o["D"], o["T"], o["L"]) == (D, tn, L)}, [(o["TK"], o["NSG"]) for o in out if o["name"] == "v4"][-1], flush=True)
a, b = mx.random.normal((4096, 4096)), mx.random.normal((4096, 4096)); s = t_(lambda: a @ b); peak = 2 * 4096**3 / s / 1e9; a, b = a.astype(mx.float16), b.astype(mx.float16); s = t_(lambda: a @ b); print("GEMM", peak, 2 * 4096**3 / s / 1e9); dump(dict(runs=out, gemm=dict(f32=peak, f16=2 * 4096**3 / s / 1e9)), "../results/perf.json")
