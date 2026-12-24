# Is it worth writing your own attention kernel?

Five versions of causal attention in Metal, against the fused kernel of MLX.

- **35 times** faster than the textbook version, about 3 times faster than composed matrix products, with linear memory.
- The library kernel still wins by **1.3 to 1.7 times** from 1024 tokens on.
- **Limits**: One chip (Apple M2), random inputs, no sliding window.
- Paper: [`paper/paper.pdf`](paper/paper.pdf)

## Run
Measured on a MacBook Air M2 (8 GB), December 2026. Python 3.12, `pip install numpy matplotlib mlx`.
```bash
cd src
python kern.py   # accuracy test
python perf.py   # timings
python figs.py   # figures and tables, from results/
```
Raw measurements are in `results/`.
