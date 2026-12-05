# Weakness 2(a) (K-3): FIMTDD training calls per instance

FIMTDD replaced by CountingFIMTDD (java/src), otherwise the authors' E1 learner strings.

| Dataset | Method | Seed | Calls per instance | Theory | Calls with weight ≠ 1 | R̄² | E1 R̄² same seed |
|---|---|---|---|---|---|---|---|
| House8L | Oza(SGBT(FIRTDD)) | 1 | 63.25 | 63.21 | 0.0 % | 0.6013 | 0.6013 |
| House8L | SGBT(Oza(FIRTDD)) | 1 | 63.25 | 63.21 | 41.7 % | 0.5751 | 0.5751 |
| abalone | Oza(SGBT(FIRTDD)) | 1 | 63.27 | 63.21 | 0.0 % | 0.4540 | 0.4540 |
| abalone | SGBT(Oza(FIRTDD)) | 1 | 63.27 | 63.21 | 41.3 % | 0.4769 | 0.4769 |
| bike | Oza(SGBT(FIRTDD)) | 1 | 63.39 | 63.21 | 0.0 % | 0.9318 | 0.9318 |
| bike | SGBT(Oza(FIRTDD)) | 1 | 63.39 | 63.21 | 41.7 % | 0.9350 | 0.9350 |
