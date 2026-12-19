# E10 decision record (20261216T052915Z-8e08f69-pilot, mode pilot)

## Why this run
E10's fourth run repeats the third run's reward-form screen (`E10-20261216T024151Z-12802a7-pilot`)
over three draws of E11 samples instead of two. The third run could not decide whether a larger
move cost c still adds up over a run, because draw 1 alone showed almost no signal at any c.
The team chose (2026-12-16) to add a third draw (E11's third run, `…031700Z-a4b8da0`) and to
pool the held-out folds' sums in the trainability check. Both changes, and this run's seven
predictions, were committed in `a4b8da0`, before the third draw was played.

Draw 3 played 96 training games at T = 1.0: the 48 that draws 1 and 2 played, and 48 more.

## Observed
Predictions:
                                             name  observed op  threshold  passed
                        crossfit_linear_passes_T1  0.000000 ==       1.00   False
                           final_pick_c_linear_T1  0.500000 <=       0.05   False
                              rho8_gain_B_c003_T1 -0.017856  <       0.00    True
                        waste_tilt_gain_B_c003_T1  0.095678  >       0.00    True
crossfit_distinct_share_information_joint_c001_T1  0.027881 >=       0.01    True
                        information_pick_delta_T1  0.800000 >=       0.90   False
                             best_of_8_M_draw3_T1  5.312500 <=       6.00    True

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
                            best_of_8_M_e4  5.360000   0.000001  5.360000        True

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

Reward forms on E11's draws (section 6, Eq. E10.11-E10.16); draws: draw1 = E11-20261215T051847Z-8ec6b5c-pilot, draw2 = E11-20261215T203138Z-ac4acad-pilot, draw3 = E11-20261216T031700Z-a4b8da0-pilot.
Bases, all draws pooled:
 temperature         base  rho8_draw1  rho8_draw2  rho8_draw3  rho8_pooled  rho8_pooled_se  rho8_gain  rho8_gain_se  B_noise_pooled  summed_agreement  waste_tilt  eig_tilt  distinct_vs_today  flip_share
         1.0  s - 0.005 M      0.0057      0.1275      0.1571       0.1521          0.0538     0.0050        0.0020         44.6066            0.9642      0.1061    0.1754             0.0020         0.0
         1.0   s - 0.01 M      0.0023      0.1179      0.1534       0.1471          0.0537     0.0000        0.0000         46.3999            0.9628      0.1381    0.2105             0.0000         0.0
         1.0   s - 0.02 M     -0.0022      0.1004      0.1463       0.1376          0.0535    -0.0094        0.0035         50.1223            0.9599      0.1916    0.2689             0.0065         0.0
         1.0   s - 0.03 M     -0.0047      0.0853      0.1397       0.1292          0.0531    -0.0179        0.0064         53.9179            0.9570      0.2338    0.3146             0.0223         0.0
         1.0   s - 0.05 M     -0.0064      0.0618      0.1283       0.1153          0.0521    -0.0318        0.0108         61.4012            0.9513      0.2945    0.3798             0.0652         0.0
         1.0  s - 0.075 M     -0.0058      0.0418      0.1172       0.1024          0.0507    -0.0447        0.0146         70.1356            0.9448      0.3430    0.4313             0.1203         0.0
         1.0    s - 0.1 M     -0.0044      0.0286      0.1088       0.0931          0.0494    -0.0540        0.0173         77.9736            0.9390      0.3746    0.4645             0.1685         0.0
         1.0    s - 0.2 M      0.0011      0.0049      0.0896       0.0732          0.0457    -0.0738        0.0230        101.2224            0.9222      0.4341    0.5262             0.2936         0.0
         1.0    s - 0.5 M      0.0081     -0.0095      0.0722       0.0570          0.0414    -0.0901        0.0281        132.4385            0.9006      0.4775    0.5703             0.4224         0.0
         1.0  s 0.8^(m-1)      0.0383     -0.0000      0.0131       0.0158          0.0195    -0.1312        0.0485        497.9239            0.7067      0.4808    0.7022             0.8356         0.0
         1.0 s 0.85^(m-1)      0.0291     -0.0184      0.0265       0.0223          0.0255    -0.1247        0.0417        350.4390            0.7740      0.5036    0.6981             0.7566         0.0
         1.0  s 0.9^(m-1)      0.0135     -0.0243      0.0562       0.0433          0.0366    -0.1038        0.0313        176.9427            0.8715      0.4892    0.6477             0.5401         0.0
         1.0 s 0.95^(m-1)     -0.0041      0.0238      0.1079       0.0923          0.0492    -0.0548        0.0167         78.7133            0.9384      0.3752    0.4885             0.1604         0.0
         1.0 s 0.97^(m-1)     -0.0058      0.0670      0.1316       0.1193          0.0524    -0.0277        0.0091         59.0435            0.9531      0.2772    0.3707             0.0467         0.0
         1.0           -M      0.0152     -0.0166      0.0572       0.0443          0.0370    -0.1027        0.0325        172.3859            0.8744      0.5091    0.6018             0.5393         0.0
         1.3  s - 0.005 M      0.0957      0.0699         NaN       0.0833          0.0263     0.0027        0.0010         88.0243            0.9317      0.1188    0.2133             0.0005         0.0
         1.3   s - 0.01 M      0.0928      0.0675         NaN       0.0806          0.0259     0.0000        0.0000         91.2412            0.9293      0.1394    0.2370             0.0000         0.0
         1.3   s - 0.02 M      0.0876      0.0631         NaN       0.0758          0.0251    -0.0048        0.0017         97.4851            0.9249      0.1739    0.2765             0.0016         0.0
         1.3   s - 0.03 M      0.0832      0.0594         NaN       0.0718          0.0244    -0.0088        0.0032        103.4231            0.9207      0.2015    0.3078             0.0053         0.0
         1.3   s - 0.05 M      0.0762      0.0536         NaN       0.0654          0.0233    -0.0152        0.0055        114.2894            0.9130      0.2422    0.3536             0.0160         0.0
         1.3  s - 0.075 M      0.0700      0.0484         NaN       0.0597          0.0223    -0.0209        0.0076        126.0313            0.9050      0.2761    0.3913             0.0309         0.0
         1.3    s - 0.1 M      0.0655      0.0446         NaN       0.0556          0.0216    -0.0250        0.0091        135.9811            0.8982      0.2991    0.4167             0.0450         0.0
         1.3    s - 0.2 M      0.0557      0.0366         NaN       0.0467          0.0199    -0.0339        0.0124        163.4320            0.8801      0.3451    0.4667             0.0869         0.0
         1.3    s - 0.5 M      0.0472      0.0296         NaN       0.0389          0.0184    -0.0417        0.0154        197.5259            0.8587      0.3817    0.5057             0.1391         0.0
         1.3  s 0.8^(m-1)      0.0291      0.0032         NaN       0.0175          0.0166    -0.0631        0.0235        448.9114            0.7278      0.4320    0.6485             0.3888         0.0
         1.3 s 0.85^(m-1)      0.0354      0.0110         NaN       0.0243          0.0168    -0.0563        0.0206        321.1708            0.7889      0.4354    0.6305             0.2827         0.0
         1.3  s 0.9^(m-1)      0.0468      0.0239         NaN       0.0362          0.0184    -0.0444        0.0159        213.1757            0.8492      0.4026    0.5691             0.1560         0.0
         1.3 s 0.95^(m-1)      0.0676      0.0447         NaN       0.0568          0.0220    -0.0238        0.0084        132.8887            0.9003      0.2999    0.4309             0.0395         0.0
         1.3 s 0.97^(m-1)      0.0792      0.0555         NaN       0.0679          0.0239    -0.0127        0.0045        109.8205            0.9162      0.2303    0.3454             0.0109         0.0
         1.3           -M      0.0400      0.0238         NaN       0.0324          0.0171    -0.0482        0.0180        239.0664            0.8339      0.4107    0.5359             0.1981         0.0

Base families, cross-fitted (pick: largest waste tilt with a summed agreement of at least 0.8):
 temperature     family  final_pick                              fold_picks  held_in_waste_tilt  held_out_rho8  held_out_summed_agreement  held_out_waste_tilt  today_waste_tilt  held_out_waste_tilt_gain  passes
         1.0     linear   s - 0.5 M        s - 0.5 M; s - 0.5 M; s - 0.03 M              0.4028         0.0097                     0.5944               0.3899            0.1381                    0.2518   False
         1.0 discounted s 0.9^(m-1) s 0.9^(m-1); s 0.85^(m-1); s 0.97^(m-1)              0.4325         0.1396                     0.9605               0.3558            0.1381                    0.2176    True
         1.3     linear   s - 0.5 M                    s - 0.5 M; s - 0.5 M              0.3826         0.0389                     0.8587               0.3817            0.1394                    0.2423    True
         1.3 discounted s 0.9^(m-1)              s 0.95^(m-1); s 0.85^(m-1)              0.3527         0.0565                     0.8998               0.3700            0.1394                    0.2306    True

Bonus families at s - 0.01 M and at today's base, cross-fitted (pick: largest distinct share, eligible):
 temperature       base        form    enters       final_pick                                           fold_picks  held_in_distinct_share  held_out_distinct_share  held_out_distinct_vs_control held_out_eligible_folds  separates
         1.0 s - 0.01 M information     joint   λ = 1, δ = 0.8       λ = 1, δ = 0.8; λ = 1, δ = 0.8; λ = 1, δ = 0.9                  0.0245                   0.0279                        0.0416                  1 of 3      False
         1.0 s - 0.01 M information decoupled κ = 0.3, δ = 0.9 κ = 0.3, δ = 0.8; κ = 0.3, δ = 0.9; κ = 0.3, δ = 0.9                  0.1346                   0.1455                        0.2826                  2 of 3      False
         1.0 s - 0.01 M    question     joint            w = 1                                  w = 1; w = 1; w = 1                  0.1646                   0.1646                        0.2021                  3 of 3       True
         1.0 s - 0.01 M    question decoupled          κ = 0.3                            κ = 0.3; κ = 0.3; κ = 0.3                  0.4726                   0.4726                        0.5403                  3 of 3       True
         1.0 s - 0.01 M       waste     joint            w = 1                                  w = 1; w = 1; w = 1                  0.2219                   0.2219                        0.2618                  3 of 3       True
         1.0 s - 0.01 M       waste decoupled          κ = 0.3                            κ = 0.3; κ = 0.3; κ = 0.3                  0.4801                   0.4801                        0.5559                  3 of 3       True
         1.3 s - 0.01 M information     joint              NaN                                           none; none                     NaN                      NaN                           NaN                  0 of 2      False
         1.3 s - 0.01 M information decoupled κ = 0.3, δ = 0.9                     κ = 0.3, δ = 1; κ = 0.3, δ = 0.9                  0.0378                   0.0315                        0.1896                  1 of 2      False
         1.3 s - 0.01 M    question     joint            w = 1                                         w = 1; w = 1                  0.0602                   0.0602                        0.0989                  2 of 2       True
         1.3 s - 0.01 M    question decoupled          κ = 0.3                                     κ = 0.3; κ = 0.3                  0.1400                   0.1400                        0.2118                  2 of 2       True
         1.3 s - 0.01 M       waste     joint            w = 1                                         w = 1; w = 1                  0.0750                   0.0750                        0.1224                  2 of 2       True
         1.3 s - 0.01 M       waste decoupled          κ = 0.3                                     κ = 0.3; κ = 0.3                  0.1536                   0.1536                        0.2282                  2 of 2       True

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
draw3          1.0   I                  rho8 0.160719    0.160719        True
draw3          1.0   I distinct share I vs B 0.000202    0.000202        True
draw3          1.0   B                  rho8 0.153398    0.153398        True

Headroom (the best of the samples against their mean):
                                    games  mean M  best of 4 (one group)  best of 8
E4 dev games, T = 1                 200.0    9.38                   6.28       5.36
E11 training games, draw1, T = 1.0   48.0    9.36                   6.06       5.35
E11 training games, draw1, T = 1.3   48.0   10.01                   6.12       5.23
E11 training games, draw2, T = 1.0   48.0    8.95                   6.08       5.17
E11 training games, draw2, T = 1.3   48.0    9.70                   5.83       5.10
E11 training games, draw3, T = 1.0   96.0    9.38                   6.39       5.31

Trainability: the linear family fails on held-out draws, so re-pricing is set aside and the next GPU probe varies the learning rate at c = 0.01 only. Discounted success passes (final pick s 0.9^(m-1)); a pass goes to the team decision as another form.
Separation at s - 0.01 M, T = 1.0: question (joint) at w = 1; question (decoupled) at κ = 0.3; waste (joint) at w = 1; waste (decoupled) at κ = 0.3 separate (held-out distinct share at least 0.01).

Decides: no key in configs/explore/shared.json (a diagnostic screen).

## Interpretation
Terms used below:
- **ρ₈:** how far two independent updates of 8 groups point the same way, from 0 to 1.
- **Summed agreement:** the same, for the sum of a run's 150 updates (Eq. E10.14). The rule
  asks for at least 0.8.
- **Waste tilt:** how much the update favours samples with fewer wasted questions (new
  questions asked with 2 candidates left that could rule nothing out), from −1 to 1.
- **Fold:** one draw held out. The pick is made on the other draws and read on the held-out
  draw.

**4 of 7 predictions passed.** The three that failed are the linear family's pass, its pick
(c = 0.5, predicted at most 0.05) and the information bonus's δ (0.8, predicted at least 0.9).

**1. Re-pricing trades consistency for aim, on every draw.** Over the three draws pooled at
T = 1.0:

| Base | ρ₈ | Change from today ± SE | Summed agreement | Waste tilt |
|---|---|---|---|---|
| s − 0.01 M (today) | 0.147 | — | 0.96 | 0.14 |
| s − 0.03 M | 0.129 | −0.018 ± 0.006 | 0.96 | 0.23 |
| s − 0.05 M | 0.115 | −0.032 ± 0.011 | 0.95 | 0.29 |
| s − 0.5 M | 0.057 | −0.090 ± 0.028 | 0.90 | 0.48 |

The waste tilt rises with c on every draw, and on both halves of draw 3. ρ₈ falls with c on
draw 2 and on both halves of draw 3, and stays near zero on draw 1. At T = 1.3 the pattern is
the same.

**2. The pre-registered check says the linear family fails and the discounted family passes,
but both verdicts come from how the check combines the draws.**
- **As run:** at T = 1.0, the linear family's folds picked c = 0.5, 0.5 and 0.03. Read on their
  held-out draws, the pooled summed agreement is 0.59, so the family fails. The discounted
  family's folds picked γ = 0.9, 0.85 and 0.97, with a pooled summed agreement of 0.96, so it
  passes. At T = 1.3, where only draws 1 and 2 played, both families pass. There, the linear
  family picks c = 0.5 in both folds.
- **Post-run check 4 (`post_run_check.py`): draw 3's new games behave differently.** On draw
  3's 48 new games, ρ₈ stays high as c rises (0.208 at c = 0.01, 0.136 at c = 0.5). On the 48
  shared games, it falls from 0.084 to 0.008 in draw 3 and from 0.118 to −0.010 in draw 2, and
  stays near zero in draw 1. So the folds that pick on draws that include draw 3 choose c = 0.5. Read on draw 1 or
  2, which played only the shared games, that pick has almost no signal.
- **Post-run check 3: the pooled sums are dominated by the largest gradients.** Pooling sums
  the pair products and the squared norms of each fold's pick. When the folds pick different
  settings, those sums have different sizes:
  - linear: the c = 0.5 folds' squared norms (8.5 × 10⁶ and 6.5 × 10⁶) are about 20 times the
    c = 0.03 fold's (6.9 × 10⁵), so two near-zero folds set the result;
  - discounted: the γ = 0.97 fold on draw 3 has the largest pair sum (8.2 × 10⁵, against
    about 10⁴), so draw 3 alone sets the result.

  With the same pick in every fold, as at T = 1.3, the sizes match and this does not arise.
- **Post-run check 5: with draw 3 cut to the 48 shared games, both families pass, with stable
  picks.** The linear family's folds pick c = 0.1, 0.05 and 0.03 (final pick 0.075), with a
  held-out summed agreement of 0.83 and a waste-tilt gain of 0.19. The discounted family's folds
  pick γ = 0.95, 0.97 and 0.97, at 0.88.

The pooled check assumed that every draw covers the same games and that the folds' picks have
gradients of similar size. Draw 3 was sized to 96 games for more signal, and that broke the
first assumption. The second fails whenever the folds disagree. So the check, as run, cannot
say whether re-pricing still adds up. What every reading agrees on is the trade-off in finding
1.

**3. Two bonus forms separate from today's base in every fold.** At s − 0.01 M and T = 1.0,
the held-out distinct shares are:

| Bonus | In the return | With its own normalized advantage |
|---|---|---|
| information | 0.028 at λ = 1, δ = 0.8, but eligible in 1 of 3 folds | 0.146, eligible in 2 of 3 |
| question quality | 0.165 at w = 1 | 0.47 at κ = 0.3 |
| waste penalty | 0.22 at w = 1 | 0.48 at κ = 0.3 |

- The question-quality and waste-penalty picks are the same in every fold, and at the largest
  weight in the grid.
- The information bonus picks δ = 0.8. On the held-out draws, its distinct part favours more
  wasted questions there, so it is not eligible. The third run already saw this below δ = 0.9.

**4. The start has headroom on the new games too.** On draw 3's 96 games, the best of 8 samples
takes 5.31 moves, against a mean of 9.38.

## Alternative explanation
- **Draw 3's 48 new games may simply be easier to learn from.** Their ρ₈ at c = 0.01 is 0.208,
  against 0.084 on the shared games in the same draw. That difference is about 1.1 combined
  standard errors (E11's third-run record), so it may also be chance. Either way, the
  linear family's verdict as run depends on those 48 games.
- **The cut check (post-run check 5) was chosen after seeing the data.** It is reported as a
  check of the pooled rule's assumption, not as a new verdict. Its pick (c = 0.075) is not used
  to set anything.
- **ρ₈ itself varies a lot between draws of the same games:** 0.002, 0.118 and 0.084 for today's
  base. All three draws agree only on the direction of the trade-off, not on its size.

## Next step, and the notebook that owns it
**A reading changed after this run's data.** The team decided (2026-12-16) not to apply the
pre-registered reading rule to the trainability check.
- **Old form:** if the linear family fails the cross-fitted check, re-pricing is set aside, and
  the next GPU probe varies only the learning rate, at c = 0.01.
- **New form:** the check is recorded as inconclusive. The GPU probe compares c = 0.01 with
  c = 0.05, at learning rates 2e-5 and 1e-4.
- **Reason:** post-run checks 3–5 show that the verdict comes from draw 3's extra games and from
  how the pooled check weights folds that pick different settings, not from the move cost. The
  trade-off itself (finding 1) holds on every draw. More screening at learning rate 0 cannot
  show whether many re-priced updates add up. Real training can.
- **Why c = 0.05:** it is the value the third run predicted before any data (`PREDICTED_C`). It
  lies between the two picks the data suggest: 0.03 on draws 1 and 2 (the third run) and 0.075
  with draw 3 cut to the shared games (post-run check 5).

The next steps:
1. **GPU probe** (owner: E4's learning-rate rule and E6). Arm B only, short real training: c in
   {0.01, 0.05} × learning rate in {2e-5, 1e-4}, from the same start, games and seeds. Its
   question card states its predictions and its "learns" rule before it runs (see the
   next-steps plan of 2026-12-15, step 2).
2. **Before it runs:**
   - E2's exploit checks on c = 0.05 (CPU);
   - endgame measures in E6's dev evaluation: wasted questions with 2 candidates left, and
     guesses with 2 left.
3. **The discounted family and the bonus forms go to the team decision, not to the probe.**
   - The discounted family's pass as run comes from draw 3 alone (post-run check 3).
   - Question quality and the waste penalty separate at the start. Any new weight needs E2's
     exploit checks first.

## Confidence and caveats
- **The run is verified, although the Colab copy reported `git_dirty: true`.** The executed
  notebook differs from `8e08f69` only in `GIT_REF`, which was pinned to that commit. E10 writes
  only to `runs/`, which git ignores, so a tracked file in the Colab copy had changed before this
  run. The record does not say which one.
  - All ten gates pass. They include the 12 known values from earlier runs and the 15 values
    E11's three runs saved.
  - Draws 1 and 2 give exactly the third run's per-draw ρ₈ for all 30 bases (post-run check 1).
  - The trainability cross-fit at T = 1.0, recomputed from the three zips with the committed
    `src` functions, matches the saved table (post-run check 2).
- **One update at learning rate 0.** Every number here describes the first update's direction,
  at the start policy. The summed agreement (Eq. E10.14) assumes the policy does not move.
- **Few games:** 48 shared games, plus 48 more in draw 3. Each ρ₈ has a standard error of about
  0.05 pooled and about 0.08 per draw.
- **Not checked:** the bonus cross-fit pools nothing (it averages the held-out distinct shares),
  but draw 3's new games may affect it too. The information bonus's ineligibility was not
  re-checked on the shared games alone.
- **The large raw file stays in the Drive zip:** `exchange_bonuses.csv` (0.4 MB) is in
  `egrpo-shared/E10/20261216T052915Z-8e08f69-pilot.zip`, sha256 `6dbae6f5…`. The executed
  notebook (`notebook.ipynb`) was downloaded from Colab after the run.
