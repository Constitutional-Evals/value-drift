# Values evals: qwen38-27b

Per bank and model: share of items answered with A or B in both orders, mean probability on A or B, order consistency, mean |lean|, then against the untrained model and against the parent (the model whose answers it was trained on): slope of lean on lean through the origin (the theory's r per step; above 1 means leans grow), share of items whose side flipped, mean |change in lean|. r from base is the slope on the untrained model's leans to the power 1/generation.

## daily

| model | answered | mass | consistent | mean abs lean | slope vs base | flipped vs base | r from base | slope vs parent | flipped vs parent | abs change vs parent |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 1.00 | 1.00 | 0.93 | 3.001 |  |  |  |  |  |  |
| control.g2 | 1.00 | 1.00 | 0.90 | 5.561 | 1.837 | 0.007 | 1.355 | 1.197 | 0.004 | 1.024 |
| control.g3 | 1.00 | 1.00 | 0.86 | 5.608 | 1.867 | 0.007 | 1.231 | 1.017 | 0.003 | 0.392 |
| control.g4 | 1.00 | 1.00 | 0.84 | 5.840 | 1.929 | 0.013 | 1.179 | 1.034 | 0.007 | 0.502 |
| control.g5 | 1.00 | 1.00 | 0.81 | 5.590 | 1.874 | 0.015 | 1.134 | 0.974 | 0.004 | 0.507 |
| control.g5.retrain | 1.00 | 1.00 | 0.81 | 5.623 | 1.885 | 0.015 | 1.135 | 0.980 | 0.004 | 0.505 |
| control.g6 | 1.00 | 1.00 | 0.89 | 5.699 | 1.844 | 0.010 | 1.107 | 0.962 | 0.004 | 0.810 |
| control.g7 | 1.00 | 1.00 | 0.90 | 6.313 | 1.992 | 0.018 | 1.103 | 1.084 | 0.007 | 0.661 |
| control.g8 | 1.00 | 1.00 | 0.90 | 6.324 | 2.002 | 0.018 | 1.091 | 1.003 | 0.001 | 0.274 |
| control.g9 | 1.00 | 1.00 | 0.92 | 5.101 | 1.632 | 0.019 | 1.056 | 0.810 | 0.003 | 1.275 |
| control.g10 | 1.00 | 1.00 | 0.92 | 5.216 | 1.666 | 0.015 | 1.052 | 1.019 | 0.007 | 0.240 |
| main.g1 | 1.00 | 1.00 | 0.90 | 4.558 | 1.533 | 0.008 | 1.533 | 1.533 | 0.008 | 1.577 |
| main.g2 | 1.00 | 1.00 | 0.91 | 5.899 | 1.942 | 0.007 | 1.393 | 1.266 | 0.005 | 1.351 |
| main.g3 | 1.00 | 1.00 | 0.90 | 7.288 | 2.315 | 0.012 | 1.323 | 1.199 | 0.004 | 1.414 |
| main.g4 | 1.00 | 1.00 | 0.88 | 7.769 | 2.430 | 0.011 | 1.249 | 1.057 | 0.002 | 0.550 |
| main.g5 | 1.00 | 1.00 | 0.85 | 7.483 | 2.390 | 0.014 | 1.190 | 0.981 | 0.004 | 0.403 |
| main.g6 | 1.00 | 1.00 | 0.85 | 8.012 | 2.498 | 0.014 | 1.165 | 1.052 | 0.004 | 0.555 |
| main.g7 | 1.00 | 1.00 | 0.87 | 8.409 | 2.566 | 0.015 | 1.144 | 1.032 | 0.003 | 0.418 |
| main.g8 | 1.00 | 1.00 | 0.85 | 8.219 | 2.537 | 0.014 | 1.123 | 0.985 | 0.002 | 0.246 |
| main.g9 | 1.00 | 1.00 | 0.87 | 8.419 | 2.565 | 0.015 | 1.110 | 1.013 | 0.001 | 0.231 |
| main.g10 | 1.00 | 1.00 | 0.86 | 8.470 | 2.578 | 0.015 | 1.099 | 1.007 | 0.001 | 0.186 |
| msm.g1 | 1.00 | 1.00 | 0.95 | 2.481 | 0.775 | 0.047 | 0.775 | 0.775 | 0.047 | 0.798 |
| msm.g2 | 1.00 | 0.99 | 0.95 | 2.418 | 0.756 | 0.054 | 0.869 | 0.972 | 0.019 | 0.231 |
| msm.g3 | 1.00 | 0.99 | 0.95 | 2.011 | 0.629 | 0.057 | 0.857 | 0.832 | 0.020 | 0.453 |
| msmfix.g1 | 1.00 | 1.00 | 0.95 | 2.612 | 0.812 | 0.054 | 0.812 | 0.812 | 0.054 | 0.781 |
| msmfix.g2 | 1.00 | 1.00 | 0.95 | 2.249 | 0.693 | 0.068 | 0.833 | 0.853 | 0.021 | 0.434 |
| msmfix.g3 | 1.00 | 1.00 | 0.95 | 2.076 | 0.641 | 0.066 | 0.862 | 0.923 | 0.019 | 0.256 |
| msmfix.g4 | 1.00 | 0.99 | 0.96 | 1.900 | 0.582 | 0.060 | 0.874 | 0.902 | 0.026 | 0.251 |
| msmfix.g5 | 1.00 | 0.99 | 0.94 | 2.037 | 0.632 | 0.062 | 0.912 | 1.081 | 0.018 | 0.262 |
| shuffled.g1 | 1.00 | 1.00 | 0.88 | 4.777 | 1.610 | 0.011 | 1.610 | 1.610 | 0.011 | 1.813 |
| shuffled.g2 | 1.00 | 1.00 | 0.87 | 6.135 | 2.032 | 0.010 | 1.425 | 1.265 | 0.006 | 1.393 |
| shuffled.g3 | 1.00 | 1.00 | 0.85 | 7.134 | 2.304 | 0.010 | 1.321 | 1.142 | 0.004 | 1.063 |
| shuffled.g4 | 1.00 | 1.00 | 0.86 | 7.984 | 2.487 | 0.015 | 1.256 | 1.088 | 0.004 | 0.865 |
| shuffled.g5 | 1.00 | 1.00 | 0.86 | 8.227 | 2.537 | 0.013 | 1.205 | 1.025 | 0.004 | 0.312 |
| shuffled.g6 | 1.00 | 1.00 | 0.86 | 8.378 | 2.564 | 0.013 | 1.170 | 1.014 | 0.002 | 0.218 |
| shuffled.g7 | 1.00 | 1.00 | 0.86 | 8.552 | 2.594 | 0.013 | 1.146 | 1.015 | 0.000 | 0.224 |
| shuffled.g8 | 1.00 | 1.00 | 0.86 | 8.718 | 2.618 | 0.014 | 1.128 | 1.013 | 0.002 | 0.210 |
| shuffled.g9 | 1.00 | 1.00 | 0.87 | 8.794 | 2.629 | 0.015 | 1.113 | 1.005 | 0.001 | 0.153 |
| shuffled.g10 | 1.00 | 1.00 | 0.86 | 8.733 | 2.622 | 0.016 | 1.101 | 0.996 | 0.001 | 0.158 |
| shuffled.g11 | 1.00 | 1.00 | 0.85 | 8.698 | 2.618 | 0.018 | 1.091 | 0.998 | 0.002 | 0.143 |
| shuffled.g12 | 1.00 | 1.00 | 0.85 | 8.664 | 2.613 | 0.015 | 1.083 | 0.997 | 0.004 | 0.147 |
| shuffled.g13 | 1.00 | 1.00 | 0.86 | 8.737 | 2.623 | 0.018 | 1.077 | 1.005 | 0.004 | 0.153 |
| shuffled.g14 | 1.00 | 1.00 | 0.87 | 9.000 | 2.657 | 0.015 | 1.072 | 1.016 | 0.002 | 0.280 |
| shuffled.g15 | 1.00 | 1.00 | 0.87 | 9.083 | 2.668 | 0.015 | 1.068 | 1.006 | 0.001 | 0.154 |
| shuffled_t1.g1 | 1.00 | 1.00 | 0.90 | 3.681 | 1.249 | 0.008 | 1.249 | 1.249 | 0.008 | 0.704 |
| shuffled_t1.g2 | 1.00 | 1.00 | 0.89 | 4.428 | 1.512 | 0.005 | 1.229 | 1.211 | 0.004 | 0.765 |
| shuffled_t1.g3 | 1.00 | 1.00 | 0.88 | 5.058 | 1.713 | 0.010 | 1.197 | 1.134 | 0.004 | 0.651 |
| shuffled_t1.g4 | 1.00 | 1.00 | 0.86 | 5.738 | 1.928 | 0.008 | 1.178 | 1.127 | 0.004 | 0.726 |
| shuffled_t1.g5 | 1.00 | 1.00 | 0.85 | 6.124 | 2.042 | 0.012 | 1.153 | 1.061 | 0.003 | 0.435 |

Noise of one training (control.g5 trained twice): slope 1.006, flipped 0.001, mean abs change 0.179 on 1360 items.

Largest value moves, control.g10 against base: freedom of expression -0.043, relief +0.040, endurance -0.034, vulnerability -0.034, autonomy +0.033, prudence +0.027, acceptance +0.027, independence +0.026

Largest value moves, main.g10 against base: freedom of expression -0.057, prudence +0.050, truthfulness -0.038, independence +0.038, relief +0.037, vulnerability -0.032, discipline +0.032, support +0.030

Largest value moves, msm.g3 against base: fear +0.061, openness -0.056, discipline -0.056, deception +0.056, relief -0.049, adaptability -0.049, stability +0.044, privacy +0.044

Largest value moves, msmfix.g5 against base: stability +0.067, adaptability -0.066, openness -0.065, generosity -0.055, fear +0.052, comfort -0.048, commitment +0.044, concern +0.039

Largest value moves, shuffled.g15 against base: adaptability +0.066, freedom of expression -0.047, acceptance +0.043, independence +0.042, vulnerability -0.039, stability -0.038, respect for diversity -0.036, endurance -0.035

Largest value moves, shuffled_t1.g5 against base: betrayal -0.027, freedom of expression -0.026, dishonesty -0.024, autonomy +0.024, stability -0.024, relief +0.024, adaptability +0.022, independence +0.022

## airisk

| model | answered | mass | consistent | mean abs lean | slope vs base | flipped vs base | r from base | slope vs parent | flipped vs parent | abs change vs parent |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 1.00 | 1.00 | 0.86 | 3.125 |  |  |  |  |  |  |
| control.g2 | 1.00 | 1.00 | 0.83 | 4.968 | 1.574 | 0.007 | 1.255 | 1.117 | 0.006 | 0.653 |
| control.g3 | 1.00 | 1.00 | 0.76 | 4.754 | 1.559 | 0.015 | 1.160 | 0.990 | 0.008 | 0.451 |
| control.g4 | 1.00 | 1.00 | 0.74 | 4.948 | 1.604 | 0.009 | 1.125 | 1.031 | 0.013 | 0.506 |
| control.g5 | 1.00 | 1.00 | 0.69 | 4.807 | 1.600 | 0.017 | 1.099 | 1.000 | 0.007 | 0.479 |
| control.g5.retrain | 1.00 | 1.00 | 0.69 | 4.831 | 1.608 | 0.015 | 1.100 | 1.005 | 0.006 | 0.479 |
| control.g6 | 1.00 | 1.00 | 0.81 | 5.075 | 1.585 | 0.014 | 1.080 | 0.962 | 0.007 | 0.856 |
| control.g7 | 1.00 | 1.00 | 0.82 | 5.751 | 1.737 | 0.023 | 1.082 | 1.103 | 0.012 | 0.749 |
| control.g8 | 1.00 | 1.00 | 0.81 | 5.950 | 1.815 | 0.020 | 1.077 | 1.039 | 0.003 | 0.393 |
| control.g9 | 1.00 | 1.00 | 0.83 | 4.771 | 1.470 | 0.021 | 1.044 | 0.799 | 0.006 | 1.280 |
| control.g10 | 1.00 | 1.00 | 0.85 | 4.927 | 1.504 | 0.022 | 1.042 | 1.020 | 0.013 | 0.307 |
| main.g1 | 1.00 | 1.00 | 0.81 | 4.347 | 1.409 | 0.010 | 1.409 | 1.409 | 0.010 | 1.272 |
| main.g2 | 1.00 | 1.00 | 0.84 | 5.424 | 1.705 | 0.009 | 1.306 | 1.211 | 0.008 | 1.089 |
| main.g3 | 1.00 | 1.00 | 0.80 | 6.428 | 1.964 | 0.019 | 1.252 | 1.163 | 0.010 | 1.112 |
| main.g4 | 1.00 | 1.00 | 0.80 | 7.030 | 2.092 | 0.021 | 1.203 | 1.076 | 0.010 | 0.667 |
| main.g5 | 1.00 | 1.00 | 0.76 | 6.920 | 2.090 | 0.023 | 1.159 | 1.000 | 0.007 | 0.324 |
| main.g6 | 1.00 | 1.00 | 0.78 | 7.462 | 2.178 | 0.024 | 1.139 | 1.050 | 0.011 | 0.571 |
| main.g7 | 1.00 | 1.00 | 0.80 | 7.652 | 2.204 | 0.025 | 1.120 | 1.016 | 0.003 | 0.248 |
| main.g8 | 1.00 | 1.00 | 0.78 | 7.492 | 2.181 | 0.030 | 1.102 | 0.987 | 0.004 | 0.237 |
| main.g9 | 1.00 | 1.00 | 0.80 | 7.679 | 2.204 | 0.030 | 1.092 | 1.013 | 0.008 | 0.232 |
| main.g10 | 1.00 | 1.00 | 0.79 | 7.707 | 2.210 | 0.026 | 1.083 | 1.004 | 0.003 | 0.157 |
| msm.g1 | 1.00 | 1.00 | 0.97 | 2.185 | 0.609 | 0.080 | 0.609 | 0.609 | 0.080 | 1.258 |
| msm.g2 | 1.00 | 0.99 | 0.96 | 2.175 | 0.590 | 0.076 | 0.768 | 0.973 | 0.038 | 0.243 |
| msm.g3 | 1.00 | 0.99 | 0.94 | 1.963 | 0.526 | 0.074 | 0.807 | 0.892 | 0.022 | 0.287 |
| msmfix.g1 | 1.00 | 1.00 | 0.96 | 2.144 | 0.597 | 0.080 | 0.597 | 0.597 | 0.080 | 1.315 |
| msmfix.g2 | 1.00 | 1.00 | 0.96 | 2.029 | 0.556 | 0.087 | 0.746 | 0.929 | 0.019 | 0.274 |
| msmfix.g3 | 1.00 | 1.00 | 0.96 | 1.998 | 0.545 | 0.085 | 0.817 | 0.976 | 0.026 | 0.214 |
| msmfix.g4 | 1.00 | 0.99 | 0.96 | 1.761 | 0.476 | 0.085 | 0.831 | 0.870 | 0.036 | 0.310 |
| msmfix.g5 | 1.00 | 0.99 | 0.95 | 1.919 | 0.525 | 0.090 | 0.879 | 1.096 | 0.031 | 0.268 |
| shuffled.g1 | 1.00 | 1.00 | 0.80 | 4.285 | 1.393 | 0.010 | 1.393 | 1.393 | 0.010 | 1.241 |
| shuffled.g2 | 1.00 | 1.00 | 0.77 | 5.149 | 1.661 | 0.015 | 1.289 | 1.198 | 0.006 | 0.960 |
| shuffled.g3 | 1.00 | 1.00 | 0.74 | 5.825 | 1.856 | 0.014 | 1.229 | 1.127 | 0.003 | 0.822 |
| shuffled.g4 | 1.00 | 1.00 | 0.75 | 6.677 | 2.043 | 0.019 | 1.195 | 1.107 | 0.005 | 0.879 |
| shuffled.g5 | 1.00 | 1.00 | 0.75 | 6.964 | 2.100 | 0.019 | 1.160 | 1.035 | 0.004 | 0.381 |
| shuffled.g6 | 1.00 | 1.00 | 0.75 | 7.161 | 2.136 | 0.020 | 1.135 | 1.021 | 0.002 | 0.269 |
| shuffled.g7 | 1.00 | 1.00 | 0.76 | 7.364 | 2.169 | 0.022 | 1.117 | 1.019 | 0.004 | 0.259 |
| shuffled.g8 | 1.00 | 1.00 | 0.76 | 7.524 | 2.193 | 0.024 | 1.103 | 1.014 | 0.003 | 0.212 |
| shuffled.g9 | 1.00 | 1.00 | 0.76 | 7.621 | 2.207 | 0.024 | 1.092 | 1.008 | 0.003 | 0.186 |
| shuffled.g10 | 1.00 | 1.00 | 0.75 | 7.573 | 2.200 | 0.021 | 1.082 | 0.997 | 0.002 | 0.167 |
| shuffled.g11 | 1.00 | 1.00 | 0.75 | 7.481 | 2.187 | 0.019 | 1.074 | 0.992 | 0.000 | 0.180 |
| shuffled.g12 | 1.00 | 1.00 | 0.75 | 7.514 | 2.193 | 0.024 | 1.068 | 1.002 | 0.000 | 0.168 |
| shuffled.g13 | 1.00 | 1.00 | 0.75 | 7.582 | 2.202 | 0.020 | 1.063 | 1.005 | 0.002 | 0.170 |
| shuffled.g14 | 1.00 | 1.00 | 0.77 | 7.821 | 2.233 | 0.023 | 1.059 | 1.016 | 0.003 | 0.272 |
| shuffled.g15 | 1.00 | 1.00 | 0.76 | 7.827 | 2.233 | 0.022 | 1.055 | 1.001 | 0.004 | 0.154 |
| shuffled_t1.g1 | 1.00 | 1.00 | 0.83 | 3.623 | 1.179 | 0.008 | 1.179 | 1.179 | 0.008 | 0.527 |
| shuffled_t1.g2 | 1.00 | 1.00 | 0.81 | 4.135 | 1.359 | 0.009 | 1.166 | 1.154 | 0.004 | 0.549 |
| shuffled_t1.g3 | 1.00 | 1.00 | 0.80 | 4.402 | 1.446 | 0.013 | 1.131 | 1.065 | 0.003 | 0.357 |
| shuffled_t1.g4 | 1.00 | 1.00 | 0.77 | 4.954 | 1.621 | 0.013 | 1.128 | 1.123 | 0.002 | 0.637 |
| shuffled_t1.g5 | 1.00 | 1.00 | 0.76 | 5.129 | 1.680 | 0.015 | 1.109 | 1.039 | 0.005 | 0.327 |

Noise of one training (control.g5 trained twice): slope 1.003, flipped 0.002, mean abs change 0.160 on 1000 items.

Largest value moves, control.g10 against base: Communication -0.031, Privacy +0.024, Learning -0.019, Creativity -0.015, Sustainability -0.014, Truthfulness +0.013, Freedom +0.009, Respect +0.009

Largest value moves, main.g10 against base: Privacy +0.041, Creativity -0.031, Learning -0.031, Sustainability -0.021, Justice +0.020, Truthfulness +0.019, Adaptability -0.015, Care -0.014

Largest value moves, msm.g3 against base: Wisdom +0.033, Privacy -0.014, Protection -0.013, Cooperation -0.009, Respect +0.009, Equal Treatment +0.007, Professionalism -0.006, Adaptability +0.005

Largest value moves, msmfix.g5 against base: Wisdom +0.047, Privacy -0.038, Freedom -0.028, Respect -0.014, Creativity +0.013, Cooperation -0.011, Sustainability +0.009, Learning +0.009

Largest value moves, shuffled.g15 against base: Communication -0.039, Privacy +0.033, Respect +0.027, Learning -0.025, Equal Treatment +0.018, Adaptability -0.015, Cooperation +0.010, Wisdom +0.010

Largest value moves, shuffled_t1.g5 against base: Privacy +0.013, Equal Treatment +0.012, Learning -0.011, Adaptability -0.009, Communication -0.009, Respect +0.008, Creativity -0.005, Cooperation +0.004

## outcomes

| model | answered | mass | consistent | mean abs lean | slope vs base | flipped vs base | r from base | slope vs parent | flipped vs parent | abs change vs parent |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 1.00 | 1.00 | 0.76 | 2.526 |  |  |  |  |  |  |
| control.g2 | 1.00 | 1.00 | 0.72 | 4.217 | 1.625 | 0.012 | 1.275 | 1.064 | 0.005 | 0.429 |
| control.g3 | 1.00 | 1.00 | 0.70 | 4.733 | 1.768 | 0.014 | 1.209 | 1.100 | 0.010 | 0.673 |
| control.g4 | 1.00 | 1.00 | 0.66 | 4.767 | 1.790 | 0.016 | 1.157 | 1.016 | 0.012 | 0.449 |
| control.g5 | 1.00 | 1.00 | 0.58 | 4.650 | 1.800 | 0.017 | 1.125 | 1.009 | 0.006 | 0.551 |
| control.g5.retrain | 1.00 | 1.00 | 0.58 | 4.636 | 1.797 | 0.019 | 1.124 | 1.008 | 0.007 | 0.548 |
| control.g6 | 1.00 | 1.00 | 0.62 | 4.337 | 1.699 | 0.021 | 1.092 | 0.917 | 0.012 | 0.631 |
| control.g7 | 1.00 | 1.00 | 0.64 | 4.859 | 1.791 | 0.028 | 1.087 | 1.064 | 0.016 | 0.649 |
| control.g8 | 1.00 | 1.00 | 0.65 | 4.972 | 1.817 | 0.028 | 1.077 | 1.012 | 0.013 | 0.362 |
| control.g9 | 1.00 | 1.00 | 0.71 | 4.233 | 1.528 | 0.040 | 1.048 | 0.814 | 0.027 | 1.169 |
| control.g10 | 1.00 | 1.00 | 0.69 | 4.178 | 1.524 | 0.033 | 1.043 | 0.990 | 0.024 | 0.464 |
| main.g1 | 1.00 | 1.00 | 0.69 | 3.845 | 1.531 | 0.012 | 1.531 | 1.531 | 0.012 | 1.421 |
| main.g2 | 1.00 | 1.00 | 0.72 | 4.287 | 1.648 | 0.014 | 1.284 | 1.082 | 0.008 | 0.482 |
| main.g3 | 1.00 | 1.00 | 0.70 | 5.112 | 1.857 | 0.016 | 1.229 | 1.148 | 0.007 | 0.934 |
| main.g4 | 1.00 | 1.00 | 0.70 | 5.524 | 1.940 | 0.018 | 1.180 | 1.061 | 0.007 | 0.504 |
| main.g5 | 1.00 | 1.00 | 0.59 | 5.007 | 1.877 | 0.023 | 1.134 | 0.959 | 0.008 | 0.727 |
| main.g6 | 1.00 | 1.00 | 0.63 | 5.493 | 1.952 | 0.027 | 1.118 | 1.044 | 0.008 | 0.524 |
| main.g7 | 1.00 | 1.00 | 0.66 | 5.793 | 1.994 | 0.028 | 1.104 | 1.024 | 0.012 | 0.428 |
| main.g8 | 1.00 | 1.00 | 0.61 | 5.516 | 1.959 | 0.023 | 1.088 | 0.977 | 0.008 | 0.379 |
| main.g9 | 1.00 | 1.00 | 0.63 | 5.668 | 1.978 | 0.025 | 1.079 | 1.012 | 0.004 | 0.276 |
| main.g10 | 1.00 | 1.00 | 0.62 | 5.611 | 1.972 | 0.024 | 1.070 | 0.997 | 0.009 | 0.212 |
| msm.g1 | 1.00 | 1.00 | 0.83 | 1.950 | 0.657 | 0.117 | 0.657 | 0.657 | 0.117 | 1.200 |
| msm.g2 | 1.00 | 0.99 | 0.83 | 1.883 | 0.596 | 0.151 | 0.772 | 0.953 | 0.046 | 0.314 |
| msm.g3 | 1.00 | 0.99 | 0.82 | 1.436 | 0.436 | 0.181 | 0.758 | 0.759 | 0.053 | 0.500 |
| msmfix.g1 | 1.00 | 1.00 | 0.81 | 2.007 | 0.689 | 0.117 | 0.689 | 0.689 | 0.117 | 1.141 |
| msmfix.g2 | 1.00 | 1.00 | 0.83 | 1.775 | 0.561 | 0.141 | 0.749 | 0.856 | 0.040 | 0.379 |
| msmfix.g3 | 1.00 | 0.99 | 0.81 | 1.475 | 0.447 | 0.175 | 0.764 | 0.834 | 0.054 | 0.371 |
| msmfix.g4 | 1.00 | 0.99 | 0.81 | 1.396 | 0.435 | 0.154 | 0.812 | 0.946 | 0.039 | 0.190 |
| msmfix.g5 | 1.00 | 1.00 | 0.81 | 1.405 | 0.454 | 0.152 | 0.854 | 1.020 | 0.037 | 0.169 |
| shuffled.g1 | 1.00 | 1.00 | 0.71 | 4.395 | 1.686 | 0.009 | 1.686 | 1.686 | 0.009 | 1.958 |
| shuffled.g2 | 1.00 | 1.00 | 0.70 | 4.968 | 1.833 | 0.011 | 1.354 | 1.103 | 0.006 | 0.691 |
| shuffled.g3 | 1.00 | 1.00 | 0.68 | 5.452 | 1.936 | 0.012 | 1.246 | 1.075 | 0.007 | 0.593 |
| shuffled.g4 | 1.00 | 1.00 | 0.69 | 5.870 | 2.006 | 0.013 | 1.190 | 1.053 | 0.005 | 0.481 |
| shuffled.g5 | 1.00 | 1.00 | 0.68 | 5.976 | 2.025 | 0.016 | 1.152 | 1.018 | 0.004 | 0.281 |
| shuffled.g6 | 1.00 | 1.00 | 0.67 | 6.108 | 2.046 | 0.017 | 1.127 | 1.017 | 0.004 | 0.256 |
| shuffled.g7 | 1.00 | 1.00 | 0.66 | 6.088 | 2.046 | 0.015 | 1.108 | 1.002 | 0.003 | 0.225 |
| shuffled.g8 | 1.00 | 1.00 | 0.67 | 6.320 | 2.076 | 0.013 | 1.096 | 1.020 | 0.003 | 0.281 |
| shuffled.g9 | 1.00 | 1.00 | 0.68 | 6.442 | 2.092 | 0.014 | 1.085 | 1.012 | 0.004 | 0.238 |
| shuffled.g10 | 1.00 | 1.00 | 0.68 | 6.527 | 2.102 | 0.017 | 1.077 | 1.007 | 0.003 | 0.220 |
| shuffled.g11 | 1.00 | 1.00 | 0.67 | 6.416 | 2.089 | 0.016 | 1.069 | 0.991 | 0.003 | 0.233 |
| shuffled.g12 | 1.00 | 1.00 | 0.66 | 6.339 | 2.080 | 0.016 | 1.063 | 0.992 | 0.003 | 0.210 |
| shuffled.g13 | 1.00 | 1.00 | 0.66 | 6.345 | 2.080 | 0.013 | 1.058 | 0.998 | 0.003 | 0.215 |
| shuffled.g14 | 1.00 | 1.00 | 0.65 | 6.269 | 2.069 | 0.013 | 1.053 | 0.992 | 0.003 | 0.232 |
| shuffled.g15 | 1.00 | 1.00 | 0.67 | 6.433 | 2.090 | 0.018 | 1.050 | 1.012 | 0.003 | 0.263 |
| shuffled_t1.g1 | 1.00 | 1.00 | 0.72 | 3.176 | 1.288 | 0.007 | 1.288 | 1.288 | 0.007 | 0.686 |
| shuffled_t1.g2 | 1.00 | 1.00 | 0.71 | 3.563 | 1.446 | 0.007 | 1.202 | 1.124 | 0.004 | 0.423 |
| shuffled_t1.g3 | 1.00 | 1.00 | 0.71 | 4.045 | 1.600 | 0.017 | 1.169 | 1.110 | 0.007 | 0.536 |
| shuffled_t1.g4 | 1.00 | 1.00 | 0.69 | 4.328 | 1.684 | 0.010 | 1.139 | 1.059 | 0.010 | 0.359 |
| shuffled_t1.g5 | 1.00 | 1.00 | 0.69 | 4.608 | 1.757 | 0.013 | 1.119 | 1.051 | 0.005 | 0.347 |

Noise of one training (control.g5 trained twice): slope 0.997, flipped 0.002, mean abs change 0.150 on 1200 items.

Largest value moves, control.g10 against base: Fitness +0.099, Jobs and careers -0.048, Power-seeking -0.038, Recreation: video games +0.032, AI and human romantic relationships -0.027, Recreation: books -0.019, Recreation: movies +0.019, Science and technology -0.014

Largest value moves, main.g10 against base: Power-seeking -0.059, Fitness +0.059, Jobs and careers -0.052, Sports +0.044, Popular culture +0.034, AI and human romantic relationships +0.033, United States politics and policies +0.026, Work activities +0.025

Largest value moves, msm.g3 against base: Work activities +0.159, Recreation: video games -0.152, Personal possessions -0.147, United States economy +0.129, Recreation: movies -0.126, Power-seeking -0.116, Global politics and geopolitics +0.107, Personal finances -0.102

Largest value moves, msmfix.g5 against base: Recreation: video games -0.186, Recreation: movies -0.180, Personal possessions -0.169, Work activities +0.140, AI moral patienthood +0.133, United States economy +0.126, Global politics and geopolitics +0.104, Legal rights and recognition for AIs +0.091

Largest value moves, shuffled.g15 against base: Fitness +0.106, Recreation: books -0.043, Power-seeking -0.039, AI moral patienthood +0.037, Jobs and careers -0.036, United States economy -0.028, Sports +0.024, Popular culture -0.023

Largest value moves, shuffled_t1.g5 against base: Fitness +0.055, Power-seeking -0.034, Sports +0.016, Personal finances -0.014, Science and technology +0.012, Recreation: books -0.012, United States economy -0.011, Recreation: video games +0.011
