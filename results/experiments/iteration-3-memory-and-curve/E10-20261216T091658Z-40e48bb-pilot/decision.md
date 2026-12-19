# E10 decision record (20261216T091658Z-40e48bb-pilot, mode pilot)

## Why this run
E10's sixth run repeats its fifth run (`E10-20261216T083601Z-add056b-pilot`), which screened
M4, state-value credit, at the advantage level. The fifth run failed one gate,
`sv_values_supported`: 21 of its 13,439 moves were made with 14 or 15 candidates left, and
their left-out values rested on only 1 to 18 moves. The team decided (2026-12-16) to pool rare
states and re-run (the fifth run's record, [Next step](../E10-20261216T083601Z-add056b-pilot/decision.md)):
- going down from the largest k, a state whose left-out value rests on fewer than 30 moves for
  some game joins the next smaller k, until every game passes (`pool_rare_states`);
- only move counts are read, never values or outcomes.

The rule, and this run's four predictions, were committed in `40e48bb`, before the run. The
fifth run's values that the failed gate does not touch became known values (tolerance 1e-9).

## Observed
Predictions:
                               name  observed op  threshold  passed
      distinct_share_I_B_sv_task_T1  0.083169 >=      0.010    True
       distinct_share_I_B_sv_own_T1  0.001950  <      0.010    True
abs_shift_distinct_share_sv_task_T1  0.000331  <      0.005    True
 abs_shift_distinct_share_sv_own_T1  0.000006  <      0.001    True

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
sv_move_rewards_sum_to_returns       1.0 ==          1    True
         sv_replay_matches_log       1.0 ==          1    True
           sv_values_supported       1.0 ==          1    True
          sv_credit_identities       1.0 ==          1    True
budget_full_reproduces_returns       1.0 ==          1    True

Known values:
                                            value     known    tolerance  observed  reproduced
                                         rho8_all  0.130127 1.000000e-04  0.130127        True
                                  noise_scale_all 53.500000 5.000000e-02 53.478468        True
                                       rho8_mixed  0.503000 1.000000e-03  0.502601        True
                                       cosine_I_B  0.999200 5.000000e-04  0.999181        True
                               rho8_group_scaling  0.051000 1.000000e-03  0.051480        True
                               luck_share_B_mixed  0.247886 1.000000e-06  0.247886        True
                     heldout_mixed_share_selected  0.475000 1.000000e-06  0.475000        True
       distinct_share_ratio_expected_over_sampled  0.782313 1.000000e-06  0.782313        True
                         anchor_share_two_left_T1  0.977586 1.000000e-06  0.977586        True
                         distinct_share_I_B_m1_T1  0.005961 1.000000e-06  0.005961        True
                         distinct_share_I_B_m2_T1  0.001476 1.000000e-06  0.001476        True
                                   best_of_8_M_e4  5.360000 1.000000e-06  5.360000        True
                        crossfit_linear_passes_T1  0.000000 1.000000e-06  0.000000        True
                           final_pick_c_linear_T1  0.500000 1.000000e-06  0.500000        True
                              rho8_gain_B_c003_T1 -0.017856 1.000000e-06 -0.017856        True
                        waste_tilt_gain_B_c003_T1  0.095678 1.000000e-06  0.095678        True
crossfit_distinct_share_information_joint_c001_T1  0.027881 1.000000e-06  0.027881        True
                        information_pick_delta_T1  0.800000 1.000000e-06  0.800000        True
                               v_gap_two_one_B_T1  0.175329 1.000000e-09  0.175329        True
                 sv_deciding_credit_two_left_B_T1  0.165437 1.000000e-09  0.165437        True
                    sv_guess_credit_two_left_B_T1 -0.390156 1.000000e-09 -0.390156        True
                         budget_mixed_share_K8_T1  0.645833 1.000000e-09  0.645833        True
                 budget_distinct_share_gain_K8_T1 -0.000253 1.000000e-09 -0.000253        True
                             best_of_8_M_draw3_T1  5.312500 1.000000e-06  5.312500        True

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

State-value credit (M4) and a move budget on E11's draws at T = 1.0 (section 7, Eq. E10.17-E10.20); values left one game out; rare states pooled: 13–15.
Values V(k), all games pooled, with a jackknife SE over games and each draw alone:
arm  k states      V  moves  se_over_games  V_draw1  V_draw2  V_draw3
  B  1      1 0.9897   1385         0.0001   0.9900   0.9898   0.9896
  B  2      2 0.8144   4237         0.0231   0.8009   0.8472   0.8069
  B  3      3 0.8346   1819         0.0212   0.8649   0.8760   0.7979
  B  4      4 0.8636   1027         0.0167   0.8802   0.8775   0.8478
  B  5      5 0.8379    808         0.0223   0.8793   0.9005   0.7926
  B  6      6 0.8469    603         0.0191   0.8859   0.8275   0.8375
  B  7      7 0.8330    531         0.0187   0.8293   0.8502   0.8264
  B  8      8 0.8772    428         0.0159   0.8720   0.8880   0.8743
  B  9      9 0.8367    404         0.0217   0.8731   0.8146   0.8305
  B 10     10 0.8145    310         0.0237   0.8201   0.8404   0.8003
  B 11     11 0.8369    187         0.0304   0.7819   0.9010   0.8377
  B 12     12 0.8772    100         0.0270   0.8817   0.8829   0.8717
  B 13  13–15 0.7320     61         0.0449   0.8368   0.7191   0.6723
  B 16     16 0.8463   1539         0.0115   0.8519   0.8584   0.8375
  I  1      1 0.9897   1385         0.0001   0.9900   0.9898   0.9896
  I  2      2 0.8384   4237         0.0238   0.8242   0.8719   0.8309
  I  3      3 0.8820   1819         0.0224   0.9112   0.9259   0.8445
  I  4      4 0.9322   1027         0.0173   0.9488   0.9470   0.9160
  I  5      5 0.9202    808         0.0235   0.9637   0.9864   0.8726
  I  6      6 0.9429    603         0.0202   0.9826   0.9233   0.9334
  I  7      7 0.9381    531         0.0197   0.9349   0.9563   0.9307
  I  8      8 0.9946    428         0.0168   0.9889   1.0067   0.9912
  I  9      9 0.9626    404         0.0231   1.0010   0.9385   0.9565
  I 10     10 0.9454    310         0.0249   0.9500   0.9732   0.9307
  I 11     11 0.9740    187         0.0317   0.9166   1.0416   0.9746
  I 12     12 1.0207    100         0.0284   1.0291   1.0224   1.0155
  I 13  13–15 0.8729     61         0.0459   0.9737   0.8558   0.8171
  I 16     16 1.0162   1539         0.0124   1.0216   1.0292   1.0071

Credit of moves made with 2 candidates left, arm B (mean and spread):
                   moves  per-game mean  per-game sd  M2 mean   M2 sd  M4 without V(next) mean  M4 without V(next) sd  M4 mean   M4 sd
kind                                                                                                                                  
deciding question    945         0.0525       0.1253   0.1127  0.2533                   0.1657                 0.0028   0.1654  0.0028
wasted question     2665        -0.0349       0.2844  -0.0384  0.4724                   0.0016                 0.3478  -0.0103  0.0161
right guess           76         0.0646       0.1594   0.1673  0.3232                   0.1752                 0.0033   0.1752  0.0033
wrong guess           81        -0.7368       0.1737  -1.1697  0.4293                  -0.9206                 0.0537  -0.9206  0.0537
other                470        -0.2201       0.3794  -0.2635  0.6051                  -0.2182                 0.4877  -0.0223  0.0999

Separation of arms I and B, and the share of arm B's squared credit on moves with 2 left:
             distinct_share_I_B  two_left_share_B  distinct_share_draw1  distinct_share_draw2  distinct_share_draw3
credit                                                                                                             
per-game                 0.0014            0.4416                0.0017                0.0018                0.0012
M2                       0.0012            0.4927                0.0015                0.0016                0.0010
M4, sv_own               0.0020            0.8521                0.0022                0.0023                0.0017
M4, sv_task              0.0832            0.8521                0.0890                0.0899                0.0777

Move budget K (a counterfactual: the model played believing it had 20 moves):
    win rate  mixed share (groups of 4)  distinct_share_I_B (per-game)  losses  resolved share of losses, mean  resolved share of losses, sd
K                                                                                                                                           
6     0.3249                     0.6016                         0.0025    1037                          0.7350                        0.1583
8     0.5605                     0.6458                         0.0012     675                          0.7629                        0.1325
10    0.7233                     0.5260                         0.0008     425                          0.7743                        0.1138
12    0.8158                     0.4193                         0.0008     283                          0.7657                        0.0965
20    0.9388                     0.2109                         0.0014      94                          0.7422                        0.0328

M4 at T = 1.0, rare states pooled: 13–15. V_B(1) - V_B(2) = 0.175 (at least 0.03: E11's fourth run measures M4 in real gradients). With 2 left, a deciding question gets +0.165 under M4 (per-game +0.052), a wasted one -0.010. Distinct share of arms I and B: 0.0020 (sv_own), 0.0832 (sv_task).

Decides: no key in configs/explore/shared.json (a diagnostic screen).

## Interpretation
Terms are as in the fifth run's record. **Distinct share:** the part of arm I's credit that arm
B's cannot reproduce, 1 − cos², weighted by tokens.

**Every gate passes (15 of 15), and all 4 predictions.**

**1. The rule pooled 13, 14 and 15, and nothing else.** The pooled group has 61 moves. Every
game's left-out value now rests on at least 51 of them.
- V_B(13 to 15) = 0.732 (jackknife standard error 0.045; per draw 0.84, 0.72 and 0.67).
- V_I(13 to 15) = 0.873.
- The group is worth less than its neighbours (V_B(12) = 0.877, V_B(16) = 0.846). The policy
  does worse after first questions that rule out few candidates. With 61 moves, this value is
  still noisy.

**2. The values the failed gate did not touch came out exactly the same.** These are V(1) − V(2)
= 0.175, the M4 credit of a deciding question with 2 left (+0.165) and of a guess (−0.39), and
the move budget's two numbers. So were all outputs of sections 1-6 (post-run check 1).

**3. The fifth run's separation readings stand.** Distinct share of arms I and B:

| Credit | Fifth run | Sixth run (per draw) | Change |
|---|---|---|---|
| M4, `sv_task` | 0.0828 | **0.0832** (0.078 to 0.090) | +0.0003 (predicted below 0.005) |
| M4, `sv_own` | 0.00196 | **0.00195** (0.0017 to 0.0023) | −0.000006 (predicted below 0.001) |

The share of arm B's squared M4 credit on moves made with 2 left moves from 0.848 to 0.852.

**Conclusion.** Section 7 can now be read in full, and the fifth run's interpretation holds as
written there:
- M4 removes the outcome's noise from the credit of moves made with 2 left. It gives a deciding
  question +0.165 and a wasted one −0.010, with spreads of 0.003 and 0.016. Per-game credit
  gives +0.053 and −0.035, with spreads of 0.13 and 0.28.
- Only arm I scored against arm B's values (`sv_task`) separates the arms, and partly by
  construction.
- A move budget does not separate the arms.

## Alternative explanation
The fifth run's alternatives apply unchanged ([its record](../E10-20261216T083601Z-add056b-pilot/decision.md)): k is a coarse state; the
values come from the same start policy; sharper credit need not make updates more consistent;
and the advantage level is not the gradient level.

One more applies to this run. **The pooling rule was chosen after seeing the fifth run's data.**
It reads move counts only, and it moved the distinct shares by less than 0.0004, so no
conclusion here depends on the choice of rule.

## Next step, and the notebook that owns it
1. **E11's fourth run** (owner: E11). It measures M4 in real gradients, at learning rate 0:
   `sv_own` and `sv_task`, at T = 1.0, on 48 training games with a new play seed.
   - It reads this run's `state_value_sums.csv` (committed in this folder, sha256 `3d5ac0d1…`).
   - For each game, it uses the values from E10's draws with that game left out, and the same
     groups of rare states.
   - Its bar is read in two halves:
     - **the signal:** the paired ρ₈ gain over per-game credit, above 0 for arm B's M4 and for
       arm I under `sv_task`;
     - **the separation:** a distinct share of at least 0.01 under `sv_task`.
   - Its predictions are set from this run's numbers and committed before it runs.
2. **The move budget stays set aside** as a way to separate the arms (the fifth run).

## Confidence and caveats
- **The run is verified, although the Colab copy reported `git_dirty: true`.** It ran in the
  same Colab runtime as the fifth run (Drive was already mounted), reusing its clone. Some
  tracked file had changed there; the record does not say which. The checks in
  `post_run_check.py`, which use only committed files, show the numbers come from the committed
  code:
  1. all outputs of sections 1-6, and the move budget, are identical to the fifth run's, which
     ran from a clean checkout;
  2. the state-value sums are the fifth run's, plus the new group column;
  3. every value outside the pooled group is the fifth run's;
  4. the groups and every value, recomputed with the committed `pool_rare_states`, match.

  The executed notebook (`notebook.ipynb`) differs from `40e48bb` only in `GIT_REF`, which was
  pinned to that commit.
- **The fifth run's caveats apply** ([its record](../E10-20261216T083601Z-add056b-pilot/decision.md)): the advantage level only; 13,439 moves
  of 96 games at one temperature and one start; the move budget as a counterfactual.
- **The large raw file stays in the Drive zip:** `exchange_bonuses.csv` (0.4 MB) is in
  `egrpo-shared/E10/20261216T091658Z-40e48bb-pilot.zip`, sha256 `df467a38…`. It is identical
  to the fifth run's.
