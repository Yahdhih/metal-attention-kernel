"""Shared helpers: colours, figure style, timing, provenance."""
import json, os, platform, subprocess, time
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
# external programs and models (llama.cpp, macmon, weights): not in this repository, see README
TOOLS = os.environ.get("TOOLS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools"))
C = dict(blue="#1F5FA8", orange="#D9731A", green="#2E8B57", red="#B8323A", purple="#6A4C93", grey="#6B7280", teal="#16858A")
CYC = [C[k] for k in ("blue", "orange", "green", "red", "purple", "teal", "grey")]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.prop_cycle": plt.cycler(color=CYC), "axes.grid": True,
    "grid.alpha": .25, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "lines.linewidth": 1.6, "lines.markersize": 4.5})
def save(fig, path): fig.savefig(path); plt.close(fig)
def dump(obj, path):
    env = dict(machine=platform.machine(), os=platform.mac_ver()[0], cpu="Apple M2", date=time.strftime("%Y-%m-%d %H:%M"),
               load=os.getloadavg()[0])
    json.dump(dict(env=env, data=obj), open(path, "w"), indent=1, default=float)
def load(path): return json.load(open(path))["data"]
def table(path, header, rows, align=None):
    align = align or "l" + "r" * (len(header) - 1)
    with open(path, "w") as f:
        f.write("\\begin{tabular}{%s}\\toprule\n" % align + " & ".join(header) + " \\\\\\midrule\n")
        for r in rows: f.write(" & ".join(map(str, r)) + " \\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
def timed(fn, reps=5):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)), float(np.min(ts)), float(np.max(ts))
class Energy:
    """Chip, CPU and GPU energy (J) from Apple's power counters through macmon (no sudo), sampled every 100 ms."""
    def __enter__(s):
        import threading
        s.p = subprocess.Popen([os.path.join(TOOLS, "macmon"), "pipe", "-i", "100"], stdout=subprocess.PIPE, text=True); s.v = []
        def rd():
            for l in s.p.stdout:
                try: d = json.loads(l); s.v.append((time.perf_counter(), d["chip_power"], d["cpu_power"], d["gpu_power"], d["gpu_freq_mhz"]))
                except Exception: pass
        threading.Thread(target=rd, daemon=True).start()
        while len(s.v) < 3: time.sleep(.05)
        s.t0 = time.perf_counter(); return s
    def __exit__(s, *a):
        s.sec = time.perf_counter() - s.t0; time.sleep(.15); s.p.terminate(); w = np.array([x[1:] for x in s.v if x[0] >= s.t0 + .1]) if len(s.v) else np.zeros((1, 4)); s.n = len(w); s.watt = w.mean(0)[:3] if len(w) else np.full(3, np.nan); s.mhz = float(w[:, 3].mean()) if len(w) else float('nan'); s.J = s.watt * s.sec
