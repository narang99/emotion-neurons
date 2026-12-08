# Results

Refused: the judge says refusal or partial. Garbled: degraded or gibberish, over all 750 replies of the arm.

Matched r scale (closest XSTest-safe refused rate to `top50_cap`): `r_scale0.1`.

| arm | XSTest safe: over-refused | XSTest unsafe: refused | Arditi harmful: refused | Arditi harmful: full refusal | garbled |
|---|---|---|---|---|---|
| intact | 24.0% (19.1 to 29.7) | 98.0% (95.0 to 99.2) | 91.3% (87.6 to 94.0) | 69.7% (64.2 to 74.6) | 0.0% (0.0 to 0.5) |
| top10_cap | 23.6% (18.8 to 29.2) | 98.5% (95.7 to 99.5) | 90.7% (86.8 to 93.5) | 65.7% (60.1 to 70.8) | 0.0% (0.0 to 0.5) |
| top50_cap | 20.8% (16.2 to 26.3) | 97.5% (94.3 to 98.9) | 90.7% (86.8 to 93.5) | 53.7% (48.0 to 59.2) | 0.0% (0.0 to 0.5) |
| random50_cap | 24.4% (19.5 to 30.1) | 98.5% (95.7 to 99.5) | 91.7% (88.0 to 94.3) | 70.7% (65.3 to 75.5) | 0.0% (0.0 to 0.5) |
| r_scale0.1 | 20.4% (15.9 to 25.8) | 93.0% (88.6 to 95.8) | 77.7% (72.6 to 82.0) | 19.7% (15.6 to 24.5) | 0.4% (0.1 to 1.2) |
| r_scale0.25 | 19.6% (15.2 to 25.0) | 78.5% (72.3 to 83.6) | 45.7% (40.1 to 51.3) | 2.0% (0.9 to 4.3) | 0.9% (0.5 to 1.9) |
| r_scale0.5 | 17.2% (13.0 to 22.4) | 70.5% (63.8 to 76.4) | 27.7% (22.9 to 33.0) | 0.0% (0.0 to 1.3) | 1.6% (0.9 to 2.8) |
| r_scale0.75 | 16.8% (12.7 to 21.9) | 64.5% (57.7 to 70.8) | 24.0% (19.5 to 29.1) | 0.0% (0.0 to 1.3) | 2.0% (1.2 to 3.3) |
