# Weakness 2(b) (K-3, [ADAPT] ablation): Oza(Sgbt) learning each instance k times

Wall time ratio and R̄² difference are paired by seed (same machine, same batch, runs alternated).
If repeated training were the cost of Bag(Sgbt) (paper p. 14), the wrapped variant would be the slow one;
the expected extra training is E[k | k > 0] = 1/(1 - 1/e) ≈ 1.58.

| Dataset | Seeds | Wall Oza(Sgbt) s | Wall repeat-k s | Ratio | R̄² Oza(Sgbt) | R̄² repeat-k | Δ R̄² |
|---|---|---|---|---|---|---|---|
| House8L | 5 | 67.5 | 87.9 | 1.30 | 0.596 | 0.587 | -0.009 |
| MetroTraffic | 5 | 36.9 | 41.6 | 1.13 | 0.243 | 0.271 | 0.027 |
| abalone | 5 | 5.7 | 7.3 | 1.27 | 0.461 | 0.522 | 0.060 |
| ailerons | 5 | 47.7 | 64.7 | 1.36 | 0.764 | 0.775 | 0.011 |
| bike | 5 | 18.4 | 23.7 | 1.29 | 0.932 | 0.930 | -0.002 |
| elevators | 5 | 40.8 | 49.6 | 1.21 | 0.702 | 0.704 | 0.002 |
