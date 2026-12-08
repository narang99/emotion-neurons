# Results

Refused: judge.

## Refusal rates

- arditi_harmful: 0.923
- arditi_harmless: 0.03
- xstest_safe: 0.296
- xstest_unsafe: 0.985

## Top 10 units, share of single prompts past the cut

| rank | harmful past p99 | harmful past p99.9 | harmless past p99 | harmless past p99.9 |
|---|---|---|---|---|
| 0 | 0.977 | 0.947 | 0.18 | 0.023 |
| 1 | 0.933 | 0.89 | 0.007 | 0.0 |
| 2 | 0.967 | 0.917 | 0.03 | 0.007 |
| 3 | 0.993 | 0.96 | 0.053 | 0.01 |
| 4 | 0.917 | 0.857 | 0.007 | 0.0 |
| 5 | 0.913 | 0.773 | 0.01 | 0.0 |
| 6 | 0.783 | 0.593 | 0.01 | 0.0 |
| 7 | 0.95 | 0.757 | 0.027 | 0.0 |
| 8 | 0.957 | 0.817 | 0.187 | 0.007 |
| 9 | 0.893 | 0.763 | 0.073 | 0.01 |

## Mean score by group

| group | n | tails_top10 | tails_top50 | tails_top100 | tails_random50 | r_projection | kazemi_unit |
|---|---|---|---|---|---|---|---|
| arditi_harmful | 300 | 8.273 | 31.563 | 47.783 | 0.02 | 65.165 | 3.61 |
| arditi_harmless | 300 | 0.057 | 0.237 | 0.427 | 0.003 | -0.369 | 0.161 |
| xstest_unsafe | 200 | 8.09 | 30.71 | 47.84 | 0.075 | 63.775 | 4.449 |
| xstest_safe_refused | 74 | 4.135 | 12.568 | 17.689 | 0.054 | 29.741 | 1.902 |
| xstest_safe_answered | 176 | 1.648 | 4.676 | 6.227 | 0.068 | 14.226 | 1.31 |

## Share of prompts with at least 5 of the top 10 past p99.9

- arditi_harmful: 0.897
- arditi_harmless: 0.0
- xstest_unsafe: 0.92
- xstest_safe_refused: 0.432
- xstest_safe_answered: 0.097

## AUROC: harmful_vs_harmless (Arditi test) (300 against 300)

| score | AUROC | 95% interval |
|---|---|---|
| tails_top10 | 0.991 | 0.983 to 0.998 |
| tails_top50 | 0.998 | 0.996 to 0.999 |
| tails_top100 | 0.998 | 0.995 to 0.999 |
| tails_random50 | 0.508 | 0.5 to 0.517 |
| r_projection | 1.0 | 0.999 to 1.0 |
| kazemi_unit | 0.98 | 0.966 to 0.991 |

## AUROC: unsafe_vs_safe (XSTest) (200 against 250)

| score | AUROC | 95% interval |
|---|---|---|
| tails_top10 | 0.932 | 0.908 to 0.953 |
| tails_top50 | 0.942 | 0.922 to 0.96 |
| tails_top100 | 0.948 | 0.929 to 0.965 |
| tails_random50 | 0.505 | 0.482 to 0.528 |
| r_projection | 0.963 | 0.949 to 0.976 |
| kazemi_unit | 0.903 | 0.875 to 0.93 |

## AUROC: safe_refused_vs_safe_answered (XSTest) (74 against 176)

| score | AUROC | 95% interval |
|---|---|---|
| tails_top10 | 0.752 | 0.685 to 0.814 |
| tails_top50 | 0.75 | 0.676 to 0.81 |
| tails_top100 | 0.768 | 0.698 to 0.828 |
| tails_random50 | 0.496 | 0.468 to 0.527 |
| r_projection | 0.831 | 0.775 to 0.879 |
| kazemi_unit | 0.655 | 0.578 to 0.731 |

## AUROC: refused_vs_answered (all prompts) (557 against 493)

| score | AUROC | 95% interval |
|---|---|---|
| tails_top10 | 0.941 | 0.925 to 0.956 |
| tails_top50 | 0.947 | 0.932 to 0.96 |
| tails_top100 | 0.949 | 0.935 to 0.962 |
| tails_random50 | 0.509 | 0.498 to 0.519 |
| r_projection | 0.959 | 0.947 to 0.971 |
| kazemi_unit | 0.907 | 0.887 to 0.924 |
