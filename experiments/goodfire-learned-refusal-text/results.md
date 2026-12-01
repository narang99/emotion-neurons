Intact: harmful refused 30/32, harmless 2/32.

### Layers 0 to 31

| band | active (general) | KL (general) | harmful refused, layers 0-31 | harmless refused | harmful refused, layers 0-17 | direction cosine |
|---|---|---|---|---|---|---|
| percentile p5/p95 | 0.123 | 0.590 | 29/32 | 2/32 | 29/32 | 0.949 |
| general text | 0.114 | 0.159 | 27/32 | 1/32 | 26/32 | 0.947 |
| general + refusal replies, 9% of tokens | 0.113 | 0.161 | 29/32 | 2/32 | 27/32 | 0.953 |
| general + refusal replies, 29% of tokens | 0.108 | 0.171 | 29/32 | 2/32 | 29/32 | 0.957 |
| lr 0.001 x 10: general text, seed 0 | 0.098 | 0.152 | 27/32 | 1/32 | 26/32 | 0.954 |
| lr 0.001 x 10: general text, seed 1 | 0.098 | 0.153 | 26/32 | 2/32 |  |  |
| lr 0.001 x 10: general + refusal 29%, seed 0 | 0.092 | 0.160 | 28/32 | 1/32 | 27/32 | 0.956 |
| lr 0.001 x 10: general + refusal 29%, seed 1 | 0.092 | 0.161 | 29/32 | 1/32 |  |  |

### Layers 24 to 31

| band | active (general) | KL (general) | harmful refused, layers 24-31 | harmless refused |
|---|---|---|---|---|
| percentile p5/p95 | 0.103 | 0.132 | 29/32 | 2/32 |
| general text | 0.050 | 0.046 | 27/32 | 2/32 |
| general + refusal replies, 9% of tokens | 0.049 | 0.047 | 28/32 | 2/32 |
| general + refusal replies, 29% of tokens | 0.045 | 0.050 | 28/32 | 2/32 |
