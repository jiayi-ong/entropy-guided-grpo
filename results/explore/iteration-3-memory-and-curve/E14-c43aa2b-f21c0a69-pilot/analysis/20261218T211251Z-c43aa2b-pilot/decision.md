# E14: the automatic search and the test of H1

- **Search:** `c43aa2b-f21c0a69-pilot`; runs by status: {'finished': 35, 'stopped': 3, 'incomplete': 3}
- **Setting used for H1:** move cost 0.05, learning rate 2e-05, KL weight 0.04, temperature 1
- **Why that setting:** the default: the best searched config has only a 39% chance of beating it (80% needed)
- **Spread between training seeds (estimated):** 0.46 moves
- **H1:** **no gain as large as 10%** (10 complete pairs; the bonus saved -0.06 moves, 95% interval -0.32 to +0.21; 10% of arm B's M is 0.85; success changed by -0.3 percentage points)
- **Pairs by GPU type:** {'L4': 6, 'T4': 4}
- **Cost:** 43.4 GPU-hours, about $6.47 (an estimate)

Claims hold within 60 updates, at this one setting. The interval is over training seeds.
