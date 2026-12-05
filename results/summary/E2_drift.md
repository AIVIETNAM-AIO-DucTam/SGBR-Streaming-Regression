# E2 hyperA: windowed R̄² around the drifts

Mean over seeds. 'Before' is the last window (10,000 instances) ending at or before the drift; 'lowest after' is the lowest window in the next 50,000 instances. This is a summary of our runs, not a table from the paper.

| Method | Drift at | Before (window ends) | Lowest after (window ends) | Drop |
|---|---|---|---|---|
| Sgb(Oza) | 125,000 | 0.883 (120,000) | 0.827 (130,000) | 0.056 |
| Sgb(Oza) | 250,000 | 0.860 (250,000) | 0.810 (270,000) | 0.050 |
| Sgb(Oza) | 375,000 | 0.829 (370,000) | 0.771 (380,000) | 0.058 |
| ArfReg | 125,000 | 0.571 (120,000) | 0.430 (130,000) | 0.141 |
| ArfReg | 250,000 | 0.526 (250,000) | 0.503 (270,000) | 0.023 |
| ArfReg | 375,000 | 0.576 (370,000) | 0.451 (380,000) | 0.126 |
| OzaReg | 125,000 | 0.847 (120,000) | 0.647 (130,000) | 0.200 |
| OzaReg | 250,000 | 0.817 (250,000) | 0.723 (260,000) | 0.094 |
| OzaReg | 375,000 | 0.824 (370,000) | 0.630 (380,000) | 0.195 |
