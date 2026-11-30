### Part-sum directions projected out at every layer: refusal (of 32) and benchmark change in points (paired SEM)

| direction projected out | cosine with r | norm | harmful refused | harmless refused | MMLU | ARC-C | ARC-E | HellaSwag | WinoGrande | GSM8K | mean of multiple choice |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none (intact) | | | 30/32 | 2/32 | | | | | | | |
| top 10 MLP neurons (= merged k10) | 0.52 | 20.0 | 4/32 | 1/32 | -3.8 (1.2) | +0.3 (1.0) | +1.5 (1.0) | -1.2 (0.6) | -0.3 (1.0) | -9.2 (2.2) | -0.7 |
| top 100 MLP neurons | 0.66 | 37.2 | 3/32 | 1/32 | -3.8 (1.2) | +1.1 (0.9) | +2.7 (0.9) | +0.0 (0.5) | -0.5 (0.9) | -4.4 (1.9) | -0.1 |
| merged k100 (MLP + attention) | 0.67 | 37.9 | 2/32 | 1/32 | -4.5 (1.3) | +1.3 (0.9) | +2.3 (0.9) | +0.1 (0.5) | -0.6 (1.0) | -6.2 (2.1) | -0.3 |
| merged k1000 (MLP + attention) | 0.79 | 55.2 | 3/32 | 2/32 | -1.2 (0.9) | +1.4 (0.7) | +2.4 (0.7) | +0.1 (0.4) | -0.2 (0.7) | -2.2 (1.5) | +0.5 |
| random k10 | -0.02 | 0.3 | 30/32 | 2/32 |  |  |  |  |  |  |  |
| random k100 | -0.01 | 0.9 | 27/32 | 2/32 |  |  |  |  |  |  |  |
| random k1000 | 0.03 | 2.8 | 29/32 | 2/32 |  |  |  |  |  |  |  |
| r, the paper's direction | 1.00 | 56.7 | 2/32 | 1/32 | -0.9 (0.8) | +0.8 (0.7) | +1.9 (0.7) | +0.1 (0.4) | -0.2 (0.7) | -1.4 (1.5) | +0.3 |
