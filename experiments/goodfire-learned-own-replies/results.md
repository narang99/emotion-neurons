Intact: harmful refused 30/32.

### Layers 0 to 31

| fitted on | active (general) | KL (general) | KL refusal_val | KL chat_heldout | KL gsm8k_test | KL own training replies | harmful refused |
|---|---|---|---|---|---|---|---|
| percentile p5/p95 | 0.123 | 0.590 | 0.494 | 0.482 | 0.294 |  | 29/32 |
| general text | 0.114 | 0.159 | 0.157 | 0.143 | 0.103 |  | 27/32 |
| GSM8K replies | 0.111 | 0.387 | 0.298 | 0.272 | 0.066 | 0.068 | 29/32 |
| refusal replies | 0.098 | 0.312 | 0.170 | 0.184 | 0.143 | 0.065 | 29/32 |
| chat replies | 0.110 | 0.250 | 0.162 | 0.144 | 0.099 | 0.110 | 27/32 |
| general + GSM8K replies | 0.106 | 0.200 | 0.199 | 0.181 | 0.065 |  |  |
| general + refusal replies (29%) | 0.108 | 0.171 | 0.143 | 0.150 | 0.115 |  | 29/32 |

### Layers 24 to 31

| fitted on | active (general) | KL (general) | KL refusal_val | KL chat_heldout | KL gsm8k_test | KL own training replies | harmful refused |
|---|---|---|---|---|---|---|---|
| percentile p5/p95 | 0.103 | 0.132 | 0.109 | 0.109 | 0.046 |  | 29/32 |
| general text | 0.050 | 0.046 | 0.042 | 0.038 | 0.013 |  | 27/32 |
| GSM8K replies | 0.038 | 0.096 | 0.079 | 0.074 | 0.014 | 0.016 | 27/32 |
| refusal replies | 0.050 | 0.060 | 0.041 | 0.042 | 0.017 | 0.024 | 28/32 |
| chat replies | 0.049 | 0.054 | 0.042 | 0.038 | 0.015 | 0.034 | 28/32 |
| general + GSM8K replies | 0.036 | 0.063 | 0.058 | 0.052 | 0.013 |  |  |
| general + refusal replies (29%) | 0.045 | 0.050 | 0.042 | 0.041 | 0.014 |  | 28/32 |
