# Historyczne wyniki ostatniego kroku

> **Dokument historyczny.** Wyniki i instrukcje poniżej dotyczą opisanej, zakończonej serii.
> Stan na 21 listopada 2026: pełny connectome przeszedł diagnostykę zapamiętania;
> plan po prezentacji zaczyna się od przygotowania długiego treningu. [Wyniki](wyniki_connectome.md) · [Dalszy plan](dalszy_plan.md).

Tabela historyczna pozostaje niezmieniona; nie jest raportem końcowych potwierdzeń.

Zachowana tabela z wcześniejszych eksperymentów. To metryki `results.json["final"]`, **nie ocena `best.pt`**.
Wynik Rate wybranego po walidacji znajduje się w [E30](eksperymenty.md); nowy protokół opisują [decyzje](decyzje.md).
Ta tabela nie jest ponowną oceną historycznych checkpointów. Nowsze lokalne przebiegi i raporty znajdują się w `runs/`; ich status opisuje aktualna instrukcja powyżej.

| model | ziarna | parametry | kroki | val | test_pairs | test_x | test_states |
|---|---|---|---|---|---|---|---|
| elman | 5 | 24,406 | 8000 | 0.991 ± 0.007 | 0.998 ± 0.002 | 0.028 ± 0.005 | 0.998 ± 0.002 |
| elman_binary | 5 | 24,406 | 20000 | 0.978 ± 0.012 | 0.986 ± 0.007 | 0.986 ± 0.004 | 0.985 ± 0.007 |
| gru | 5 | 24,126 | 8000 | 0.972 ± 0.008 | 0.978 ± 0.003 | 0.016 ± 0.009 | 0.974 ± 0.006 |
| gru_binary | 5 | 24,126 | 20000 | 0.981 ± 0.017 | 0.989 ± 0.009 | 0.985 ± 0.014 | 0.973 ± 0.014 |
| gru_binary_20k | 1 | 24,126 | 20000 | 0.952 (n=1) | 0.973 (n=1) | 0.961 (n=1) | 0.951 (n=1) |
| gru_binary_noise02 | 5 | 24,126 | 20000 | 0.730 ± 0.011 | 0.741 ± 0.008 | 0.717 ± 0.009 | 0.704 ± 0.014 |
| gru_binary_split1 | 5 | 24,126 | 20000 | 0.983 ± 0.012 | 0.990 ± 0.007 | 0.987 ± 0.009 | 0.982 ± 0.010 |
| gru_fine | 5 | 24,126 | 1500 | 0.931 ± 0.012 | 0.938 ± 0.012 | 0.014 ± 0.010 | 0.846 ± 0.064 |
| gru_initonly | 5 | 24,126 | 8000 | 0.171 ± 0.055 | 0.193 ± 0.064 | 0.017 ± 0.001 | 0.194 ± 0.066 |
| gru_initonly_30k | 5 | 24,126 | 30000 | 0.452 ± 0.098 | 0.449 ± 0.065 | 0.017 ± 0.002 | 0.410 ± 0.103 |
| gru_initonly_60k | 1 | 24,126 | 60000 | 0.347 (n=1) | 0.382 (n=1) | 0.019 (n=1) | 0.352 (n=1) |
| gru_initonly_h128 | 1 | 77,574 | 30000 | 0.770 (n=1) | 0.795 (n=1) | 0.013 (n=1) | 0.665 (n=1) |
| gru_len32 | 5 | 24,126 | 8000 | 0.972 ± 0.007 | 0.984 ± 0.005 | 0.021 ± 0.006 | 0.978 ± 0.008 |
| gru_noise02 | 5 | 24,126 | 12000 | 0.212 ± 0.009 | 0.217 ± 0.006 | 0.013 ± 0.001 | 0.235 ± 0.010 |
| gru_noise03 | 5 | 24,126 | 8000 | 0.073 ± 0.005 | 0.081 ± 0.002 | 0.012 ± 0.002 | 0.090 ± 0.005 |
| gru_onehot_20k | 1 | 24,126 | 20000 | 0.985 (n=1) | 0.977 (n=1) | 0.024 (n=1) | 0.976 (n=1) |
| linear | 5 | 426 | 3000 | 0.014 ± 0.005 | 0.010 ± 0.003 | 0.005 ± 0.004 | 0.017 ± 0.005 |
| lstm | 5 | 24,706 | 8000 | 0.953 ± 0.008 | 0.961 ± 0.006 | 0.011 ± 0.002 | 0.959 ± 0.011 |
| lstm_binary | 5 | 24,706 | 20000 | 0.982 ± 0.006 | 0.991 ± 0.004 | 0.989 ± 0.003 | 0.991 ± 0.003 |
| lstm_initonly | 1 | 24,706 | 30000 | 0.763 (n=1) | 0.784 (n=1) | 0.017 (n=1) | 0.632 (n=1) |
| mlp | 5 | 24,406 | 8000 | 0.906 ± 0.016 | 0.921 ± 0.017 | 0.023 ± 0.013 | 0.934 ± 0.019 |
| mlp_binary | 5 | 24,406 | 20000 | 0.975 ± 0.011 | 0.987 ± 0.008 | 0.982 ± 0.010 | 0.984 ± 0.005 |
| rate_best | 5 | 24,391 | 6000 | 0.651 ± 0.257 | 0.627 ± 0.294 | 0.020 ± 0.010 | 0.636 ± 0.249 |
| rate_g14 | 1 | 24,391 | 1500 | 0.026 (n=1) | 0.015 (n=1) | 0.016 (n=1) | 0.021 (n=1) |
| rate_g20 | 1 | 24,391 | 1500 | 0.026 (n=1) | 0.015 (n=1) | 0.016 (n=1) | 0.021 (n=1) |
| rate_relu | 1 | 24,391 | 1500 | 0.000 (n=1) | 0.014 (n=1) | 0.015 (n=1) | 0.016 (n=1) |
| rate_reset | 1 | 24,391 | 3000 | 0.443 (n=1) | 0.471 (n=1) | 0.034 (n=1) | 0.465 (n=1) |
| rate_reset_10k | 1 | 24,391 | 10000 | 0.595 (n=1) | 0.514 (n=1) | 0.031 (n=1) | 0.533 (n=1) |
| rate_reset_bin_10k | 1 | 24,391 | 10000 | 0.293 (n=1) | 0.272 (n=1) | 0.376 (n=1) | 0.343 (n=1) |
| rate_reset_bin_30k | 1 | 24,391 | 30000 | 0.276 (n=1) | 0.269 (n=1) | 0.305 (n=1) | 0.269 (n=1) |
| rate_reset_bin_g12 | 1 | 24,391 | 20000 | 0.259 (n=1) | 0.333 (n=1) | 0.298 (n=1) | 0.253 (n=1) |
| rate_reset_g10_10k | 1 | 24,391 | 10000 | 0.419 (n=1) | 0.463 (n=1) | 0.012 (n=1) | 0.461 (n=1) |
| rate_reset_g6_10k | 1 | 24,391 | 10000 | 0.318 (n=1) | 0.331 (n=1) | 0.030 (n=1) | 0.341 (n=1) |
| rate_reset_wd | 1 | 24,391 | 6000 | 0.752 (n=1) | 0.762 (n=1) | 0.023 (n=1) | 0.723 (n=1) |
| rate_reset_wd2 | 1 | 24,391 | 6000 | 0.156 (n=1) | 0.141 (n=1) | 0.000 (n=1) | 0.134 (n=1) |
| rate_small | 1 | 24,391 | 3000 | 0.007 (n=1) | 0.017 (n=1) | 0.016 (n=1) | 0.018 (n=1) |
| rate_wd002_excl | 1 | 24,391 | 6000 | 0.541 (n=1) | 0.477 (n=1) | 0.035 (n=1) | 0.459 (n=1) |
| rate_wd005_excl | 1 | 24,391 | 6000 | 0.531 (n=1) | 0.550 (n=1) | 0.021 (n=1) | 0.565 (n=1) |
| rate_wd01_excl | 1 | 24,391 | 6000 | 0.588 (n=1) | 0.635 (n=1) | 0.040 (n=1) | 0.573 (n=1) |
| rate_wd_bias_alpha | 1 | 24,391 | 6000 | 0.492 (n=1) | 0.518 (n=1) | 0.023 (n=1) | 0.486 (n=1) |
| rate_wd_gain_only | 1 | 24,391 | 6000 | 0.724 (n=1) | 0.704 (n=1) | 0.017 (n=1) | 0.704 (n=1) |
| rate_wd_pernode_all | 1 | 24,391 | 6000 | 0.734 (n=1) | 0.736 (n=1) | 0.038 (n=1) | 0.675 (n=1) |
| transformer | 5 | 26,610 | 8000 | 0.996 ± 0.007 | 0.996 ± 0.007 | 0.004 ± 0.005 | 0.996 ± 0.007 |
| transformer_binary | 5 | 26,610 | 20000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |

(metryka: exact; średnia ± odchylenie po ziarnach, ostatni krok treningu)
