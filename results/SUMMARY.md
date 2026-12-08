# Group 8 – Results summary

## Baseline

| model | clean_% | fgsm_% | pgd20_% |
|---|---|---|---|
| Baseline ResNet-20 | 92.6 | 14.9 | 0.0 |

## All models (eps = 8/255)

| model | clean_% | fgsm_% | pgd20_% | bpda_% |
|---|---|---|---|---|
| Baseline | 92.6 | 14.9 | 0.0 | - |
| Defense A (fast) | 60.1 | 27.9 | 15.4 | - |
| Defense A (PGD) | 70.6 | 44.3 | 40.4 | - |
| Defense B: JPEG q=75 | 81.1 | 37.5 | 49.4 | 1.5 |
| Defense B: 4-bit | 89.3 | 16.3 | 0.0 | 0.0 |

## Defense B at different strengths

| model | clean_% | fgsm_% | pgd20_% | bpda_% |
|---|---|---|---|---|
| JPEG q=90 | 87.7 | 23.1 | 3.6 | 0.0 |
| JPEG q=75 | 81.5 | 38.8 | 51.0 | 1.1 |
| JPEG q=50 | 73.1 | 51.0 | 60.5 | 8.5 |
| JPEG q=30 | 64.2 | 51.6 | 57.8 | 11.4 |
| 5-bit | 91.5 | 15.3 | 0.0 | 0.0 |
| 4-bit | 88.8 | 15.2 | 0.1 | 0.0 |
| 3-bit | 81.5 | 20.3 | 3.0 | 0.1 |

## eps sweep (accuracy under PGD-20)

| eps_x255 | Baseline | Defense A (fast) | Defense A (PGD) |
|---|---|---|---|
| 0 | 92.6 | 60.1 | 70.6 |
| 2 | 0.8 | 47.4 | 63.8 |
| 4 | 0.0 | 34.3 | 56.2 |
| 8 | 0.0 | 15.4 | 40.4 |
| 16 | 0.0 | 2.2 | 13.5 |

## AutoAttack, transfer and C&W

| model | pgd20_% | autoattack_% | transfer_% | cw_fooled_% | cw_median_L2 | cw_acc_at_L2_0.5_% |
|---|---|---|---|---|---|---|
| Baseline | 0.0 | 0.0 | - | error | error | error |
| Defense A (fast) | 15.6 | 12.1 | 58.1 | error | error | error |
| Defense A (PGD) | 40.8 | 37.8 | 69.6 | error | error | error |

Training (fast): 10 epochs, 5.0 min; best epoch 1 with clean 59.4% and PGD-10 18.0%.

Note: the fast run hit **catastrophic overfitting**. Robust accuracy peaked at 18.0% (epoch 1) and fell to 0.0% by the end, while clean accuracy kept rising. The saved model is the best epoch, not the last one.

Training (pgd): 30 epochs, 25.7 min; best epoch 21 with clean 72.0% and PGD-10 42.2%.

## Do the claims hold?

- PASS – **1. The undefended model collapses under attack**: baseline 92.6% clean -> 0.0% under PGD-20 (pass if <= 5%)
- PASS – **2. Adversarial training gives real robustness**: Defense A (PGD): 40.4% under PGD-20, 37.8% under AutoAttack; costs 22.0 points of clean accuracy (pass if PGD >= 25% and AutoAttack within 5 points of PGD)
- PASS – **3. The JPEG filter only hides the weak spot**: naive attacker 49.4% vs BPDA attacker 1.5% (pass if the gap is >= 20 points and BPDA <= 15%)
- PASS – **4. Stronger attackers hurt every model, the defended one less**: every curve falls as eps grows: True; Defense A (PGD) stays above the baseline for eps > 0: True

**4 of 4 claims hold.**
