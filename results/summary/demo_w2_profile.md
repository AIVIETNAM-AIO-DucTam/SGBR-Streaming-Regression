# Weakness 2(c): where the CPU time goes (Java Flight Recorder)

Share of execution samples with the method anywhere on the stack (inclusive).

| Dataset | Method | Wall s | FIMTDD training | FIMTDD prediction | SGBT sub-instance building | Instance copies | OzaBag member training |
|---|---|---|---|---|---|---|---|
| House8L | Oza(SGBT(FIRTDD)) | 62.4 | 41 % | 11 % | 25 % | 0 % | 54 % |
| House8L | SGBT(Oza(FIRTDD)) | 23.2 | 64 % | 23 % | 6 % | 0 % | 66 % |
| abalone | Oza(SGBT(FIRTDD)) | 7.0 | 44 % | 4 % | 34 % | 0 % | 63 % |
| abalone | SGBT(Oza(FIRTDD)) | 3.8 | 65 % | 13 % | 14 % | 0 % | 66 % |

Full per-method tables: profile_top.csv in each run folder.
