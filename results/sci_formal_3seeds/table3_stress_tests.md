# Table 3: Sensor Noise, RealSense Depth Dropout & 2x Wind Robustness Stress Tests

| Stress Condition | Scene | Method | SR (%) | Crash (%) | TO (%) | Gap (pp) | `v_succ` (m/s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| noise_0.05m | mixed | original_dp_raw | 84.72 | 8.40 | 6.88 | 2.22 | 4.68 |
| noise_0.05m | mixed | original_dp_TCMCv2 | 86.94 | 11.46 | 1.60 | 1.94 | 4.74 |
| noise_0.05m | mixed | e3b_TCMCv2 | 91.18 ± 0.77 | 7.57 ± 0.82 | 1.25 ± 0.07 | 1.06 ± 1.37 | 4.56 ± 0.02 |
| noise_0.05m | large_hard | original_dp_raw | 43.82 | 1.18 | 55.00 | 61.53 | 3.91 |
| noise_0.05m | large_hard | original_dp_TCMCv2 | 97.92 | 2.08 | 0.00 | 0.83 | 3.75 |
| noise_0.05m | large_hard | e3b_TCMCv2 | 99.33 ± 0.58 | 0.67 ± 0.58 | 0.00 ± 0.00 | 1.25 ± 1.00 | 3.45 ± 0.05 |
| noise_0.05m | staggered_hard | original_dp_raw | 49.72 | 10.69 | 39.58 | 42.50 | 3.48 |
| noise_0.05m | staggered_hard | original_dp_TCMCv2 | 91.81 | 7.64 | 0.56 | 0.83 | 3.54 |
| noise_0.05m | staggered_hard | e3b_TCMCv2 | 97.82 ± 0.63 | 1.81 ± 0.42 | 0.37 ± 0.28 | 0.19 ± 0.32 | 3.27 ± 0.07 |
| noise_0.10m | mixed | original_dp_raw | 85.69 | 7.64 | 6.67 | 0.00 | 4.67 |
| noise_0.10m | mixed | original_dp_TCMCv2 | 86.74 | 11.39 | 1.88 | 0.69 | 4.73 |
| noise_0.10m | mixed | e3b_TCMCv2 | 91.00 ± 0.11 | 7.89 ± 0.29 | 1.11 ± 0.18 | 0.88 ± 0.29 | 4.55 ± 0.02 |
| noise_0.10m | large_hard | original_dp_raw | 49.86 | 0.76 | 49.38 | 59.17 | 3.87 |
| noise_0.10m | large_hard | original_dp_TCMCv2 | 98.68 | 1.32 | 0.00 | 1.81 | 3.73 |
| noise_0.10m | large_hard | e3b_TCMCv2 | 99.68 ± 0.20 | 0.32 ± 0.20 | 0.00 ± 0.00 | 0.65 ± 0.40 | 3.48 ± 0.05 |
| noise_0.10m | staggered_hard | original_dp_raw | 55.62 | 7.36 | 37.01 | 41.53 | 3.47 |
| noise_0.10m | staggered_hard | original_dp_TCMCv2 | 94.31 | 5.21 | 0.49 | 2.78 | 3.52 |
| noise_0.10m | staggered_hard | e3b_TCMCv2 | 98.61 ± 0.49 | 1.11 ± 0.24 | 0.28 ± 0.25 | 0.56 ± 0.50 | 3.28 ± 0.07 |
| dropout_5pct | mixed | original_dp_raw | 83.82 | 8.40 | 7.78 | 0.69 | 4.70 |
| dropout_5pct | mixed | original_dp_TCMCv2 | 86.39 | 12.01 | 1.60 | 0.56 | 4.73 |
| dropout_5pct | mixed | e3b_TCMCv2 | 90.86 ± 0.34 | 7.94 ± 0.56 | 1.20 ± 0.33 | 0.88 ± 0.71 | 4.56 ± 0.02 |
| dropout_5pct | large_hard | original_dp_raw | 39.51 | 1.18 | 59.31 | 62.92 | 3.92 |
| dropout_5pct | large_hard | original_dp_TCMCv2 | 96.94 | 3.06 | 0.00 | 0.83 | 3.76 |
| dropout_5pct | large_hard | e3b_TCMCv2 | 99.33 ± 0.42 | 0.67 ± 0.42 | 0.00 ± 0.00 | 0.97 ± 0.97 | 3.42 ± 0.03 |
| dropout_5pct | staggered_hard | original_dp_raw | 44.44 | 12.01 | 43.54 | 41.39 | 3.49 |
| dropout_5pct | staggered_hard | original_dp_TCMCv2 | 90.21 | 9.17 | 0.63 | 1.25 | 3.53 |
| dropout_5pct | staggered_hard | e3b_TCMCv2 | 97.27 ± 0.61 | 2.25 ± 0.46 | 0.49 ± 0.28 | 1.30 ± 1.16 | 3.27 ± 0.06 |
| dropout_10pct | mixed | original_dp_raw | 83.47 | 8.68 | 7.85 | 0.83 | 4.71 |
| dropout_10pct | mixed | original_dp_TCMCv2 | 86.74 | 11.60 | 1.67 | 0.42 | 4.73 |
| dropout_10pct | mixed | e3b_TCMCv2 | 90.72 ± 0.35 | 8.12 ± 0.48 | 1.16 ± 0.21 | 0.88 ± 0.42 | 4.56 ± 0.02 |
| dropout_10pct | large_hard | original_dp_raw | 39.31 | 0.97 | 59.72 | 63.06 | 3.91 |
| dropout_10pct | large_hard | original_dp_TCMCv2 | 97.78 | 2.22 | 0.00 | 1.11 | 3.68 |
| dropout_10pct | large_hard | e3b_TCMCv2 | 99.14 ± 0.24 | 0.86 ± 0.24 | 0.00 ± 0.00 | 1.06 ± 0.79 | 3.30 ± 0.07 |
| dropout_10pct | staggered_hard | original_dp_raw | 44.72 | 11.53 | 43.75 | 40.00 | 3.47 |
| dropout_10pct | staggered_hard | original_dp_TCMCv2 | 89.65 | 9.86 | 0.49 | 4.31 | 3.48 |
| dropout_10pct | staggered_hard | e3b_TCMCv2 | 97.48 ± 0.54 | 2.29 ± 0.42 | 0.23 ± 0.17 | 0.60 ± 1.04 | 3.19 ± 0.08 |
| wind_2x | mixed | original_dp_raw | 82.64 | 9.65 | 7.71 | 0.83 | 4.69 |
| wind_2x | mixed | original_dp_TCMCv2 | 85.90 | 12.57 | 1.53 | 3.19 | 4.73 |
| wind_2x | mixed | e3b_TCMCv2 | 89.54 ± 0.14 | 9.28 ± 0.08 | 1.18 ± 0.21 | 1.85 ± 1.04 | 4.55 ± 0.02 |
| wind_2x | large_hard | original_dp_raw | 37.92 | 3.47 | 58.61 | 57.50 | 3.89 |
| wind_2x | large_hard | original_dp_TCMCv2 | 94.65 | 5.35 | 0.00 | 3.75 | 3.76 |
| wind_2x | large_hard | e3b_TCMCv2 | 98.12 ± 0.42 | 1.88 ± 0.42 | 0.00 ± 0.00 | 0.69 ± 0.42 | 3.47 ± 0.04 |
| wind_2x | staggered_hard | original_dp_raw | 40.21 | 15.42 | 44.38 | 40.14 | 3.45 |
| wind_2x | staggered_hard | original_dp_TCMCv2 | 84.44 | 14.93 | 0.62 | 3.89 | 3.56 |
| wind_2x | staggered_hard | e3b_TCMCv2 | 95.76 ± 0.30 | 3.80 ± 0.33 | 0.44 ± 0.11 | 2.08 ± 0.42 | 3.27 ± 0.07 |
