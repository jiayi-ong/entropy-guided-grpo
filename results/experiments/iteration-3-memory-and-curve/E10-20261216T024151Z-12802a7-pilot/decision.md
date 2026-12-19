# E10 decision record (20261216T024151Z-12802a7-pilot, mode pilot)

## Why this run
This is E10's third run: a diagnostic of the reward's form, in real gradients, on a CPU.

Arm B prices a loss against a 9-move win at 1 + 0.01 × 12 = 1.12, which is 112 moves of move
cost. H1's metric M prices the same loss at 12 moves. Yet most of M's room to improve is wasted
moves in won games: with the hint, the greedy start wins 124 of 128 dev games in 8.3 moves,
against the greedy controller's 5.05 (E3). After E11's second run, the next-steps discussion
(2026-12-15) kept H1's question (does the bonus help beyond a speed reward?) and allowed the
base reward that every arm shares to be re-priced toward M.

This run screens, from the gradient dot products that E11's two runs saved:
- **bases:** the move cost c from 0.005 to 0.5, a discounted success reward s γ^(m−1), and −M;
- **bonuses on each base:** the realized-information bonus over its weight λ and discount δ, a
  question-quality bonus (arm Q), and a penalty on questions that could rule nothing out. Each
  is screened as part of the return, and with its own normalized advantage (decoupled);
- **headroom:** the best of a game's 8 samples against their mean.

Each E11 run is one *draw* of samples. Every pick among settings is *cross-fitted*: made on all
draws but one, and read on the draw left out. The code is `12802a7`.

## Observed
Predictions:
                                                 name  observed op  threshold  passed
                                  rho8_gain_B_c005_T1 -0.034962  <       0.00    True
                           summed_agreement_B_c005_T1  0.794882 >=       0.80   False
                            waste_tilt_gain_B_c005_T1  0.167285  >       0.00    True
              distinct_share_gain_I_B_ratio20_c005_T1  0.012334  >       0.00    True
                   distinct_share_I_B_ratio20_c005_T1  0.013607  <       0.01   False
                              q_beats_i_at_every_c_T1  1.000000 ==       1.00    True
             distinct_share_gain_delta05_vs_delta1_T1 -0.000256  >       0.00   False
crossfit_distinct_share_information_decoupled_c001_T1  0.172848 >=       0.01    True
                                       best_of_8_M_e4  5.360000 <=       7.00    True

Gates:
                       name  observed op  threshold  passed
  stored_returns_reproduced       1.0 ==          1    True
     remaining_counts_whole       1.0 ==          1    True
    known_values_reproduced       1.0 ==          1    True
move_rewards_sum_to_returns       1.0 ==          1    True
         replay_matches_log       1.0 ==          1    True
        e11_returns_rebuilt       1.0 ==          1    True
           bonus_recomputed       1.0 ==          1    True
            gram_rows_match       1.0 ==          1    True
               draws_differ       1.0 ==          1    True
e11_saved_values_reproduced       1.0 ==          1    True

Known values:
                                     value     known  tolerance  observed  reproduced
                                  rho8_all  0.130127   0.000100  0.130127        True
                           noise_scale_all 53.500000   0.050000 53.478468        True
                                rho8_mixed  0.503000   0.001000  0.502601        True
                                cosine_I_B  0.999200   0.000500  0.999181        True
                        rho8_group_scaling  0.051000   0.001000  0.051480        True
                        luck_share_B_mixed  0.247886   0.000001  0.247886        True
              heldout_mixed_share_selected  0.475000   0.000001  0.475000        True
distinct_share_ratio_expected_over_sampled  0.782313   0.000001  0.782313        True
                  anchor_share_two_left_T1  0.977586   0.000001  0.977586        True
                  distinct_share_I_B_m1_T1  0.005961   0.000001  0.005961        True
                  distinct_share_I_B_m2_T1  0.001476   0.000001  0.001476        True

Per-move credit on E11's first-run games (section 5, Eq. E10.7-E10.10):
                                 T = 1.0   T = 1.3
moves after the first           3052.000  3098.000
anchored share                     0.817     0.820
  shared with a sibling game       0.637     0.599
  only repeats in its own game     0.180     0.221
moves with 2 left               1160.000  1119.000
anchored share, 2 left             0.978     0.957

 temperature credit  cos_I_B  distinct_share_I_B  two_left_share_B  two_left_share_I
         1.0   game   0.9991              0.0017            0.5119            0.5109
         1.0     m1   0.9970              0.0060            0.3720            0.3708
         1.0     m2   0.9993              0.0015            0.5735            0.5725
         1.3   game   0.9992              0.0015            0.4389            0.4277
         1.3     m1   0.9984              0.0032            0.3538            0.3491
         1.3     m2   0.9994              0.0012            0.5058            0.4971

0.817 of moves after the first share their state at T = 1.0: E11 keeps M2.

Reward forms on E11's draws (section 6, Eq. E10.11-E10.16); draws: draw1 = E11-20261215T051847Z-8ec6b5c-pilot, draw2 = E11-20261215T203138Z-ac4acad-pilot.
Bases, all draws pooled:
 temperature         base  rho8_draw1  rho8_draw2  rho8_pooled  rho8_pooled_se  rho8_gain  rho8_gain_se  B_noise_pooled  summed_agreement  waste_tilt  eig_tilt  distinct_vs_today  flip_share
         1.0  s - 0.005 M      0.0057      0.1275       0.0675          0.0561     0.0074        0.0029        110.5078            0.9157      0.1447    0.1488             0.0029         0.0
         1.0   s - 0.01 M      0.0023      0.1179       0.0601          0.0543     0.0000        0.0000        125.0093            0.9057      0.1803    0.1898             0.0000         0.0
         1.0   s - 0.02 M     -0.0022      0.1004       0.0478          0.0506    -0.0123        0.0054        159.2233            0.8829      0.2389    0.2574             0.0093         0.0
         1.0   s - 0.03 M     -0.0047      0.0853       0.0383          0.0472    -0.0219        0.0101        200.9300            0.8566      0.2842    0.3098             0.0316         0.0
         1.0   s - 0.05 M     -0.0064      0.0618       0.0252          0.0416    -0.0350        0.0177        309.6585            0.7949      0.3476    0.3834             0.0920         0.0
         1.0  s - 0.075 M     -0.0058      0.0418       0.0157          0.0366    -0.0444        0.0245        501.2041            0.7054      0.3966    0.4404             0.1689         0.0
         1.0    s - 0.1 M     -0.0044      0.0286       0.0103          0.0332    -0.0498        0.0294        767.6122            0.6099      0.4275    0.4766             0.2353         0.0
         1.0    s - 0.2 M      0.0011      0.0049       0.0027          0.0276    -0.0574        0.0393       2908.4402            0.2921      0.4838    0.5426             0.4043         0.0
         1.0    s - 0.5 M      0.0081     -0.0095       0.0005          0.0252    -0.0596        0.0471      15636.1437            0.0713      0.5228    0.5886             0.5714         0.0
         1.0  s 0.8^(m-1)      0.0383     -0.0000       0.0207          0.0314    -0.0395        0.0699        378.6308            0.7602      0.4922    0.7186             0.9068         0.0
         1.0 s 0.85^(m-1)      0.0291     -0.0184       0.0081          0.0287    -0.0520        0.0663        979.0624            0.5507      0.5248    0.7169             0.9121         0.0
         1.0  s 0.9^(m-1)      0.0135     -0.0243      -0.0028          0.0240    -0.0629        0.0554             NaN               NaN      0.5239    0.6669             0.7151         0.0
         1.0 s 0.95^(m-1)     -0.0041      0.0238       0.0083          0.0325    -0.0518        0.0299        953.9977            0.5571      0.4257    0.5012             0.2234         0.0
         1.0 s 0.97^(m-1)     -0.0058      0.0670       0.0283          0.0432    -0.0319        0.0154        275.1497            0.8135      0.3288    0.3722             0.0658         0.0
         1.0           -M      0.0152     -0.0166       0.0016          0.0253    -0.0585        0.0530       4981.0433            0.1941      0.5501    0.6211             0.7141         0.0
         1.3  s - 0.005 M      0.0957      0.0699       0.0833          0.0263     0.0027        0.0010         88.0243            0.9317      0.1188    0.2133             0.0005         0.0
         1.3   s - 0.01 M      0.0928      0.0675       0.0806          0.0259     0.0000        0.0000         91.2412            0.9293      0.1394    0.2370             0.0000         0.0
         1.3   s - 0.02 M      0.0876      0.0631       0.0758          0.0251    -0.0048        0.0017         97.4851            0.9249      0.1739    0.2765             0.0016         0.0
         1.3   s - 0.03 M      0.0832      0.0594       0.0718          0.0244    -0.0088        0.0032        103.4231            0.9207      0.2015    0.3078             0.0053         0.0
         1.3   s - 0.05 M      0.0762      0.0536       0.0654          0.0233    -0.0152        0.0055        114.2894            0.9130      0.2422    0.3536             0.0160         0.0
         1.3  s - 0.075 M      0.0700      0.0484       0.0597          0.0223    -0.0209        0.0076        126.0313            0.9050      0.2761    0.3913             0.0309         0.0
         1.3    s - 0.1 M      0.0655      0.0446       0.0556          0.0216    -0.0250        0.0091        135.9811            0.8982      0.2991    0.4167             0.0450         0.0
         1.3    s - 0.2 M      0.0557      0.0366       0.0467          0.0199    -0.0339        0.0124        163.4320            0.8801      0.3451    0.4667             0.0869         0.0
         1.3    s - 0.5 M      0.0472      0.0296       0.0389          0.0184    -0.0417        0.0154        197.5259            0.8587      0.3817    0.5057             0.1391         0.0
         1.3  s 0.8^(m-1)      0.0291      0.0032       0.0175          0.0166    -0.0631        0.0235        448.9114            0.7278      0.4320    0.6485             0.3888         0.0
         1.3 s 0.85^(m-1)      0.0354      0.0110       0.0243          0.0168    -0.0563        0.0206        321.1708            0.7889      0.4354    0.6305             0.2827         0.0
         1.3  s 0.9^(m-1)      0.0468      0.0239       0.0362          0.0184    -0.0444        0.0159        213.1757            0.8492      0.4026    0.5691             0.1560         0.0
         1.3 s 0.95^(m-1)      0.0676      0.0447       0.0568          0.0220    -0.0238        0.0084        132.8887            0.9003      0.2999    0.4309             0.0395         0.0
         1.3 s 0.97^(m-1)      0.0792      0.0555       0.0679          0.0239    -0.0127        0.0045        109.8205            0.9162      0.2303    0.3454             0.0109         0.0
         1.3           -M      0.0400      0.0238       0.0324          0.0171    -0.0482        0.0180        239.0664            0.8339      0.4107    0.5359             0.1981         0.0

Base families, cross-fitted (pick: largest waste tilt with a summed agreement of at least 0.8):
 temperature     family   final_pick                 fold_picks  held_in_waste_tilt  held_out_waste_tilt  held_out_waste_tilt_gain  held_out_summed_agreement  passes
         1.0     linear   s - 0.03 M            s - 0.1 M; none                 NaN                  NaN                       NaN                        NaN   False
         1.0 discounted s 0.97^(m-1) s 0.97^(m-1); s 0.85^(m-1)              0.3886               0.4566                    0.2825                        NaN   False
         1.3     linear    s - 0.5 M       s - 0.5 M; s - 0.5 M              0.3826               0.3826                    0.2425                     0.8512    True
         1.3 discounted  s 0.9^(m-1) s 0.95^(m-1); s 0.85^(m-1)              0.3527               0.3835                    0.2434                     0.7707   False

Bonus families at s - 0.01 M and at today's base, cross-fitted (pick: largest distinct share, eligible):
 temperature       base        form    enters       final_pick                         fold_picks  held_in_distinct_share  held_out_distinct_share  held_out_distinct_vs_control held_out_eligible_folds  separates
         1.0 s - 0.01 M information     joint   λ = 1, δ = 0.9     λ = 1, δ = 0.9; λ = 1, δ = 0.9                  0.0278                   0.0278                        0.0514                  2 of 2       True
         1.0 s - 0.01 M information decoupled κ = 0.3, δ = 0.9 κ = 0.3, δ = 0.9; κ = 0.3, δ = 0.9                  0.1728                   0.1728                        0.3834                  2 of 2       True
         1.0 s - 0.01 M    question     joint            w = 1                       w = 1; w = 1                  0.2044                   0.2044                        0.2626                  2 of 2       True
         1.0 s - 0.01 M    question decoupled          κ = 0.3                   κ = 0.3; κ = 0.3                  0.5733                   0.5733                        0.6806                  2 of 2       True
         1.0 s - 0.01 M       waste     joint            w = 1                       w = 1; w = 1                  0.2775                   0.2775                        0.3403                  2 of 2       True
         1.0 s - 0.01 M       waste decoupled          κ = 0.3                   κ = 0.3; κ = 0.3                  0.5788                   0.5788                        0.6981                  2 of 2       True
         1.3 s - 0.01 M information     joint              NaN                         none; none                     NaN                      NaN                           NaN                  0 of 2      False
         1.3 s - 0.01 M information decoupled κ = 0.3, δ = 0.9   κ = 0.3, δ = 1; κ = 0.3, δ = 0.9                  0.0378                   0.0315                        0.1896                  1 of 2      False
         1.3 s - 0.01 M    question     joint            w = 1                       w = 1; w = 1                  0.0602                   0.0602                        0.0989                  2 of 2       True
         1.3 s - 0.01 M    question decoupled          κ = 0.3                   κ = 0.3; κ = 0.3                  0.1400                   0.1400                        0.2118                  2 of 2       True
         1.3 s - 0.01 M       waste     joint            w = 1                       w = 1; w = 1                  0.0750                   0.0750                        0.1224                  2 of 2       True
         1.3 s - 0.01 M       waste decoupled          κ = 0.3                   κ = 0.3; κ = 0.3                  0.1536                   0.1536                        0.2282                  2 of 2       True

E11's saved values, recomputed (a gate):
 draw  temperature arm                 value    saved  recomputed  reproduced
draw1          1.0   I                  rho8 0.005374    0.005374        True
draw1          1.0   I distinct share I vs B 0.001973    0.001973        True
draw1          1.0   B                  rho8 0.002324    0.002324        True
draw1          1.3   I                  rho8 0.096461    0.096461        True
draw1          1.3   I distinct share I vs B 0.000843    0.000843        True
draw1          1.3   B                  rho8 0.092754    0.092754        True
draw2          1.0   I                  rho8 0.124564    0.124564        True
draw2          1.0   I distinct share I vs B 0.000574    0.000574        True
draw2          1.0   B                  rho8 0.117903    0.117903        True
draw2          1.3   I                  rho8 0.070765    0.070765        True
draw2          1.3   I distinct share I vs B 0.000635    0.000635        True
draw2          1.3   B                  rho8 0.067453    0.067453        True

Headroom (the best of the samples against their mean):
                                    games  mean M  best of 4 (one group)  best of 8
E4 dev games, T = 1                 200.0    9.38                   6.28       5.36
E11 training games, draw1, T = 1.0   48.0    9.36                   6.06       5.35
E11 training games, draw1, T = 1.3   48.0   10.01                   6.12       5.23
E11 training games, draw2, T = 1.0   48.0    8.95                   6.08       5.17
E11 training games, draw2, T = 1.3   48.0    9.70                   5.83       5.10

Trainability: the linear family fails on held-out draws, so re-pricing is set aside and the next GPU probe varies the learning rate at c = 0.01 only. Discounted success fails (final pick s 0.97^(m-1)); a pass goes to the team decision as another form.
Separation at s - 0.01 M, T = 1.0: information (joint) at λ = 1, δ = 0.9; information (decoupled) at κ = 0.3, δ = 0.9; question (joint) at w = 1; question (decoupled) at κ = 0.3; waste (joint) at w = 1; waste (decoupled) at κ = 0.3 separate (held-out distinct share at least 0.01).

Decides: no key in configs/explore/shared.json (a diagnostic screen).

## Interpretation
Terms used below:
- **ρ₈:** how far two independent updates of 8 groups point the same way, from 0 to 1.
- **Summed agreement:** the same for the sum of 150 updates (Eq. E10.14). It is a best case: it
  assumes the policy does not move during the run.
- **Waste tilt:** the within-group correlation of the advantage with asking fewer questions that
  could rule nothing out, when 2 candidates are left. Positive means the update favours less
  waste.
- **Distinct share:** the share of an update's direction that another update on the same
  samples cannot reproduce (1 − cos²).

Findings:
- **The inputs and the method are verified.** All ten gates pass. From the saved gradients, the
  screen reproduces all 12 values that E11 saved (ρ₈ of arms I and B, and their distinct share,
  for each draw and temperature) to within 10⁻⁶. The information bonus, rebuilt from the turn
  log, matches the stored one. All 11 known values reproduce.
- **Re-pricing trades consistency for direction** (T = 1.0, both draws pooled):

  | c | ρ₈ | gain over today (± SE) | summed agreement | waste tilt | distinct from today |
  |---|---|---|---|---|---|
  | 0.01 (today) | 0.060 | — | 0.91 | 0.18 | 0 |
  | 0.02 | 0.048 | −0.012 ± 0.005 | 0.88 | 0.24 | 0.009 |
  | 0.03 | 0.038 | −0.022 ± 0.010 | 0.86 | 0.28 | 0.032 |
  | 0.05 | 0.025 | −0.035 ± 0.018 | 0.79 | 0.35 | 0.092 |
  | 0.1 | 0.010 | −0.050 ± 0.029 | 0.61 | 0.43 | 0.235 |
  | 0.5 | 0.0005 | −0.060 ± 0.047 | 0.07 | 0.52 | 0.571 |

  - Each step up in c makes one update less consistent, and points it more at fewer wasted
    questions. From c = 0.02 to 0.05 the ρ₈ loss is about two standard errors below 0. The
    gains are paired on the same samples, so this is fairly firm.
  - The summed agreement stays at or above 0.8 up to c = 0.03, and falls to 0.79 at c = 0.05.
  - −M alone gives a summed agreement of only 0.19. Discounted success follows the same
    trade-off: at γ = 0.97, 0.81 and a waste tilt of 0.33.
- **The trainability rule fails at T = 1.0, but its failure does not compare re-pricing with
  today's reward.**
  - With draw 1 held out, the pick on draw 2 is c = 0.1. On draw 1 its ρ₈ is −0.004, so its
    summed agreement is undefined.
  - With draw 2 held out, no c reaches a summed agreement of 0.8 on draw 1, so nothing is
    picked.
  - On draw 1, today's own base has ρ₈ = 0.002 (summed agreement 0.26), against 0.118 on draw 2
    (0.95). The games, the start and the temperature are the same, so the difference is
    sampling noise. No c gets above 0.55 on draw 1.
  - The rule averaged a value per held-out draw. A draw like draw 1 then fails every setting,
    today's included. Applied to both draws pooled, the same picking rule chooses c = 0.03.
  - By the rule as written, re-pricing is set aside. The team chose to revisit the rule with a
    third draw (Next step).
- **At T = 1.3 the two draws agree better** (today's ρ₈: 0.093 and 0.068). There ρ₈ falls
  slowly with c, and the linear family passes: c = 0.5 in both folds, with a held-out summed
  agreement of 0.85 and a waste tilt 0.24 above today's. T = 1.3 is not the training
  temperature, so this is not used.
- **Every bonus form separates from today's base, at its largest weight that keeps every win
  above every loss** (T = 1.0, held-out distinct share):

  | Bonus | In the return | Decoupled |
  |---|---|---|
  | realized information | 0.028 (λ = 1, δ = 0.9) | 0.17 (κ = 0.3, δ = 0.9) |
  | question quality | 0.20 (w = 1) | 0.57 (κ = 0.3) |
  | waste penalty | 0.28 (w = 1) | 0.58 (κ = 0.3) |

  - Today's arm I (λ = 0.2, δ = 0.95) has 0.0013.
  - The share grows with the weight, so the rule picks the largest weight allowed. In every
    family both folds picked the same setting, so the held-in and held-out values are equal.
    With two draws they can differ only when the folds' picks differ.
  - A distinct share describes the start policy's first update. It does not show that the
    trained policies would differ.
  - **Where the distinct part points depends on δ, not on the weight.** For the information
    bonus in the return, the distinct part's waste tilt is −0.19 at δ = 0.5, −0.11 at 0.7,
    −0.03 at 0.8, +0.07 at 0.9, +0.10 at 0.95 and −0.02 at 1. A bonus that pays mostly for early
    information favours the games that then waste more questions with 2 left. So the rule
    skipped δ ≤ 0.8 and picked δ = 0.9.
  - For the question and waste bonuses, the distinct part points strongly at fewer wasted
    questions (0.57 to 0.64) and higher question EIG (0.89 to 0.98). This is partly by
    construction, because these bonuses are built from the same questions. Their shuffled
    controls differ from them more than the base does (0.26 to 0.70), so what they add is
    specific to the game that earned it.
- **The discount δ alone does not separate the bonus** (the prediction failed). At λ = 0.2 the
  distinct share is 0.0020 at δ = 0.5, 0.0013 at 0.95 and 0.0023 at 1: lowest near today's
  0.95. A possible reason, not measured: at δ = 0.95 the bonus pays less for later information,
  which repeats the move cost; at δ = 1 it repeats the outcome; at δ = 0.5 it repeats neither as
  much.
- **The start has large headroom** (the prediction passed). On E4's 200 dev games, the best of
  8 samples takes 5.36 moves on average, against a mean of 9.38 and the greedy controller's
  5.05. The best of the 4 samples in one group takes 6.28. E11's training games agree (best of
  8: 5.10 to 5.35). The start's own samples hold nearly efficient play, which RL could sharpen
  toward.
- **Predictions: 6 of 9 passed.** The three that failed:
  - the summed agreement at c = 0.05 is 0.795, against ≥ 0.8;
  - arm I's distinct share at c = 0.05 and λ = 1 is 0.0136, against < 0.01. The real gradients
    separate the arms more than E10's advantage-level grid suggested;
  - the δ prediction (above).

## Alternative explanation
- **Draw 1's near-zero ρ₈ may come from its samples rather than from the policy.** E11's first
  run was seeded only through the parity trainer's seed, at an earlier commit (`8ec6b5c`). Both
  runs reproduce their own saved values, and E11's second record found the difference within
  the two runs' noise. A third draw tests this.
- **The waste tilt rises with c partly by construction.** Under s − cM, the advantage in an
  all-won group is −c times the game's moves, minus the group's mean, and a wasted question is
  a move. So a larger c ties the advantage to fewer wasted questions by arithmetic alone. Whether
  training then wastes fewer questions is not measured here.
- **The summed agreement is a best case.** During a run the policy moves, and AdamW rescales
  each parameter.
- **A large bonus weight may be farmable.** At λ = 1 the bonus is as large as a win. E2's
  exploit checks have not run for any of the picked weights.

## Next step, and the notebook that owns it
The team chose (2026-12-16) to add a third draw before deciding the GPU probe, and to revise
the trainability check before that draw is screened.
1. **E11's third run** (T4, about an hour): one more draw, at T = 1.0 only, of 96 training games
   (the same first 48, and 48 more). It saves per-game gradients only (no per-move blocks) and
   plays with a new `play_seed` (1216). Its predictions are in E11's card.
2. **E10's fourth run** (CPU, about 10 minutes), after the new run is appended to `e11_draws`:
   the same screen over three draws.
   - **A rule changed after this run's data: the trainability check.**
     - Old form: each fold's held-out summed agreement and waste-tilt gain were averaged over
       the folds. A fold with no pick, or with ρ₈ ≤ 0 on its held-out draw, made the family
       fail.
     - New form: each fold's pick is still read only on its held-out draw. But the folds' signal
       and noise sums are pooled (Eq. E10.13), and ρ₈ and the summed agreement are computed once
       from them. The waste tilt is pooled the same way, and compared with today's base on the
       same draws. Every fold still needs a pick.
     - Reason: all draws measure the same policy, games and temperature, so their differences
       are sampling noise. One draw of 48 games should count by its size, not veto the result.
       The selection bias stays removed, because no pick is read on a draw it was picked on.
     - On this run's two draws, the revised check would fail too: with draw 2 held out, nothing
       is eligible on draw 1 alone. So the revision decides nothing without a third draw.
   - Its predictions are written in E10's card before E11's third run.
3. **Then the GPU probe** (arm B only, short real training; E4's learning-rate rule and E6),
   by this run's reading rule. If the linear family passes, the probe compares c = 0.01 with its
   pick, at learning rates 2e-5 and 1e-4. If not, it varies the learning rate at c = 0.01 only.
4. **Separation goes to the team decision, not to the probe.** Any new weight needs E2's
   exploit checks first.

## Confidence and caveats
- **The inputs are verified.** Both E11 zips matched their sha256 in the config, and the
  manifests' hash matched. The executed notebook differs from `12802a7` only in `GIT_REF`, which
  was pinned to that commit, and `git_dirty` is false.
- **Two draws of 48 games are weak evidence for any single value at T = 1.0.** The pooled ρ₈
  there has a jackknife standard error of about 0.05, about the size of the value itself. The
  paired gains are firmer, because they compare settings on the same samples.
- **Every gradient number describes one update at learning rate 0,** from the start policy.
- **The tilts are computed on advantages, not on gradients.**
- **Part of the data was seen during development.** The smoke fixture is a real slice of E11's
  first run: 2 of its 48 games, at both temperatures, with synthetic Gram matrices. Smoke runs
  showed advantage-level numbers for those 2 games (such as the waste tilt rising with c) while
  the predictions were being written.
- **No rule was changed for this run.** Its reading follows the rule as written. The revised
  trainability check applies from the fourth run.
- **Raw rows:** `exchange_bonuses.csv` (every bonus setting, per draw; 418 KB) stays in the
  Drive zip `egrpo-shared/E10/20261216T024151Z-12802a7-pilot.zip`, sha256 `9c97e8b1…`. The
  executed notebook (`notebook.ipynb`) was downloaded from Colab after the run.
