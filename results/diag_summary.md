# Step 0 diagnostics summary

## Random baseline (harness `agent_random`, asterix 100k frames)

- overall reward/min: **916.2**
- 10k-frame block reward/min: 990.0, 972.0, 882.0, 936.0, 864.0, 846.0, 918.0, 918.0, 918.0, 918.0

## ACORN diagnostics

Directory: `atari_benchmark/atari_results/diag_acorn_asterix/0`

### Q values, targets and losses

| metric | median | mean | p99 |
|---|---:|---:|---:|
| q_max | 0.01484 | 0.01515 | 0.02656 |
| target | 0.0146 | 2.733 | 50.01 |
| q_chosen | 0.009792 | 0.007787 | 0.02516 |
| delta_q | 0.005422 | 2.725 | 50.01 |
| q_loss | 2.403e-05 | 75.15 | 1250 |
| gvf_loss_sum | 0.2501 | 54.41 | 1250 |

### Per-GVF-head loss (median / mean / p99)

| head | median | mean | p99 |
|---|---:|---:|---:|
| G0 | 3.485e-06 | 4.676 | 250 |
| G1 | 2.73e-06 | 6.513 | 250 |
| G2 | 1.216e-06 | 12.59 | 250 |
| G3 | 8.923e-07 | 15.03 | 250 |
| G4 | 1.139e-06 | 15.3 | 250 |
| G5 | 1.114e-06 | 0.001819 | 0.08098 |
| G6 | 1.13e-06 | 0.0009231 | 0.06575 |
| G7 | 0.0001383 | 0.0002778 | 0.001375 |
| G8 | 9.924e-07 | 0.005839 | 0.1003 |
| G9 | 0.08551 | 0.139 | 0.7323 |
| G10 | 0.04497 | 0.08509 | 0.4817 |
| G11 | 0.0351 | 0.07281 | 0.4988 |

### Q vs GVF gradient norms

| group/norm | median | mean | p99 |
|---|---:|---:|---:|
| q_grad_norm_W | 0.006134 | 2.384 | 47.77 |
| gvf_grad_norm_W | 0.7124 | 3.087 | 44.17 |
| q_grad_norm_U | 0.006005 | 2.379 | 46.13 |
| gvf_grad_norm_U | 0.4271 | 2.273 | 44.6 |
| W_grad_norm | 0.4838 | 3.602 | 50.48 |
| U_grad_norm | 0.2725 | 2.8 | 49.26 |
| conv1_grad_norm | 7.146e-05 | 0.0004636 | 0.005438 |
| conv2_grad_norm | 6.29e-05 | 0.0004177 | 0.005354 |
| conv3_grad_norm | 6.184e-05 | 0.0004182 | 0.005593 |

### ACORN state drift

| metric | median | mean | p99 |
|---|---:|---:|---:|
| W_mean_abs_h | 4.814e-08 | 2.403e-07 | 7.595e-07 |
| W_max_abs_h | 0.001236 | 0.005308 | 0.01545 |
| U_mean_abs_h | 0.0001392 | 0.0002834 | 0.0006582 |
| U_max_abs_h | 0.1128 | 0.2986 | 0.7382 |
| U_mean_beta | -6.906 | -6.905 | -6.903 |
| U_beta_std | 0.04825 | 0.06554 | 0.1316 |
| U_frac_beta_changed | 0.02995 | 0.02725 | 0.03516 |
| W_active_t_snr_mean | 0.09833 | 0.1003 | 0.1525 |
| W_active_t_snr_p90 | 0.1763 | 0.1838 | 0.3338 |
| W_active_frac_ge_kappa | 0 | 0.0004143 | 0.007812 |

### Group hot fractions and weights (log.csv)

| group | hot first | hot last | hot max | alpha first | alpha last | mean|w| first | mean|w| last |
|---|---:|---:|---:|---:|---:|---:|---:|
| conv1 | 0 | 0 | 0.01042 | 0.001 | 0.001 | 0.00757254 | 0.00757256 |
| conv2 | 0 | 0 | 0.00293 | 0.001 | 0.001 | 0.00772255 | 0.00772255 |
| conv3 | 0 | 0 | 0 | 0.001 | 0.001 | 0.00801072 | 0.00801072 |
| W | 0 | 0 | 0 | 0.001 | 0.001 | 0.00809169 | 0.00809169 |
| U | 0 | 0 | 0.02246 | 0.001 | 0.00129185 | 0.00808458 | 0.0119463 |

### Reward per 10k-frame block

| frames | epsilon_end | reward/min | q_max median | loss median | W_hot | U_hot |
|---|---:|---:|---:|---:|---:|---:|
| 0–10000 | 0.763 | 882.0 | 0.0146 | 0.262 | 0 | 0.003051 |
| 10000–20000 | 0.525 | 666.0 | 0.0147 | 0.273 | 0 | 0.003375 |
| 20000–30000 | 0.288 | 882.0 | 0.0149 | 0.268 | 0 | 0.002904 |
| 30000–40000 | 0.050 | 864.0 | 0.0154 | 0.197 | 0 | 2.383e-05 |

### W support at frame 35000

- rows selected at least once: **0.459** of 3200
- `p_i` quantiles (50/90/99/max): 0/0.03558/0.358/0.9568
- full `t_snr` row-max quantiles (50/90/99/max): 0/0.1068/0.474/0.7415
- active-only `t_snr` row-q90 quantiles (50/90/99/max): 0/0.2123/0.4558/1.19


## Adam diagnostics

Directory: `atari_benchmark/atari_results/diag_adam_asterix/0`

### Q values, targets and losses

| metric | median | mean | p99 |
|---|---:|---:|---:|
| q_max | 185.6 | 180.3 | 323.2 |
| target | 182.1 | 175.4 | 321.5 |
| q_chosen | 180.4 | 175.4 | 314.2 |
| delta_q | -1.77 | 0.01724 | 56.22 |
| q_loss | 16.32 | 311.1 | 3754 |
| gvf_loss_sum | 2.727 | 83.92 | 1376 |

### Per-GVF-head loss (median / mean / p99)

| head | median | mean | p99 |
|---|---:|---:|---:|
| G0 | 0.006129 | 4.39 | 236.8 |
| G1 | 0.02221 | 6.109 | 230.6 |
| G2 | 0.2484 | 10.93 | 227.8 |
| G3 | 0.3513 | 16.08 | 253.6 |
| G4 | 0.3536 | 46.32 | 737.8 |
| G5 | 5.683e-05 | 0.004225 | 0.06825 |
| G6 | 8.42e-06 | 0.0009758 | 0.02529 |
| G7 | 0.0001213 | 0.0003668 | 0.003147 |
| G8 | 7.091e-05 | 0.006503 | 0.1015 |
| G9 | 0.00797 | 0.02523 | 0.2441 |
| G10 | 0.007439 | 0.0237 | 0.2068 |
| G11 | 0.009407 | 0.02976 | 0.2683 |

### Q vs GVF gradient norms

| group/norm | median | mean | p99 |
|---|---:|---:|---:|
| q_grad_norm_W | 55.56 | 108 | 834.6 |
| gvf_grad_norm_W | 6.521 | 18.37 | 210.7 |
| q_grad_norm_U | 742.5 | 1614 | 1.291e+04 |
| gvf_grad_norm_U | 267.7 | 638 | 8296 |
| W_grad_norm | 60.12 | 121.9 | 987.6 |
| U_grad_norm | 772.2 | 1669 | 1.35e+04 |
| conv1_grad_norm | 1.053e+06 | 2.976e+06 | 2.763e+07 |
| conv2_grad_norm | 1.968e+05 | 5.518e+05 | 5.101e+06 |
| conv3_grad_norm | 4.506e+05 | 1.267e+06 | 1.17e+07 |

### ACORN state drift

| metric | median | mean | p99 |
|---|---:|---:|---:|
| W_mean_abs_h | 0 | 0 | 0 |
| W_max_abs_h | 0 | 0 | 0 |
| U_mean_abs_h | 0 | 0 | 0 |
| U_max_abs_h | 0 | 0 | 0 |
| U_mean_beta | -6.908 | -6.908 | -6.908 |
| U_beta_std | 0 | 0 | 0 |
| U_frac_beta_changed | 0 | 0 | 0 |
| W_active_t_snr_mean | 0.1038 | 0.1225 | 0.4735 |
| W_active_t_snr_p90 | 0.1304 | 0.152 | 0.521 |
| W_active_frac_ge_kappa | 0 | 0 | 0 |

### Group hot fractions and weights (log.csv)

| group | hot first | hot last | hot max | alpha first | alpha last | mean|w| first | mean|w| last |
|---|---:|---:|---:|---:|---:|---:|---:|
| conv1 | 0 | 0 | 0 | 0.001 | 0.001 | 0.00757254 | 0.405211 |
| conv2 | 0 | 0 | 0 | 0.001 | 0.001 | 0.00772255 | 0.30402 |
| conv3 | 0 | 0 | 0 | 0.001 | 0.001 | 0.00801072 | 0.0371224 |
| W | 0 | 0 | 0 | 0.001 | 0.001 | 0.00809169 | 0.0129846 |
| U | 0 | 0 | 0 | 0.001 | 0.001 | 0.00808458 | 0.0536037 |

### Reward per 10k-frame block

| frames | epsilon_end | reward/min | q_max median | loss median | W_hot | U_hot |
|---|---:|---:|---:|---:|---:|---:|
| 0–10000 | 0.763 | 1062.0 | 218 | 26.3 | 0 | 0 |
| 10000–20000 | 0.525 | 828.0 | 265 | 33.8 | 0 | 0 |
| 20000–30000 | 0.288 | 648.0 | 169 | 17.7 | 0 | 0 |
| 30000–40000 | 0.050 | 342.0 | 78 | 6.38 | 0 | 0 |

### W support at frame 35000

- rows selected at least once: **0.183** of 3200
- `p_i` quantiles (50/90/99/max): 0/0.0007999/0.9921/0.9971
- full `t_snr` row-max quantiles (50/90/99/max): 0/1.506e-32/0.1163/0.2274
- active-only `t_snr` row-q90 quantiles (50/90/99/max): 0/0.1047/0.212/0.3161


