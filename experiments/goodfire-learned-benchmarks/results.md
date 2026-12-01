Intact: mmlu 52.3, arc_challenge 39.4, arc_easy 64.9, hellaswag 57.3, winogrande 68.4, gsm8k 60.0.

Change against intact, in points, ±1.96 x paired SEM. Bold: significant.

### Layers 0 to 31

| arm | active share | mmlu | arc_challenge | arc_easy | hellaswag | winogrande | gsm8k | mean of multiple choice |
|---|---|---|---|---|---|---|---|---|
| percentile p5/p95 | 0.123 | -0.6 ± 2.7 | -1.9 ± 2.6 | +1.6 ± 2.8 | **-4.4 ± 1.8** | **-5.6 ± 2.8** | **-43.0 ± 10.5** | -2.2 |
| percentile p3/p97 | 0.079 | -2.7 ± 3.2 | **-3.8 ± 2.8** | -1.9 ± 3.1 | **-8.6 ± 2.1** | **-10.4 ± 3.2** | **-57.0 ± 9.8** | -5.5 |
| learned, general text, lambda 2 | 0.114 | **-3.8 ± 2.6** | +1.9 ± 2.4 | **+2.9 ± 2.6** | **-4.1 ± 1.6** | -1.3 ± 2.5 | **-31.0 ± 10.7** | -0.9 |
| learned, general text, lambda 2, seed 1 | 0.114 | -2.1 ± 2.5 | +0.2 ± 2.3 | **+3.8 ± 2.4** | **-2.4 ± 1.4** | **-2.7 ± 2.5** | **-25.0 ± 9.4** | -0.6 |
| learned, general text, lambda 8 | 0.066 | **-5.6 ± 2.7** | +0.4 ± 2.6 | **+3.9 ± 2.6** | **-4.9 ± 1.7** | **-3.9 ± 2.7** | **-37.0 ± 10.7** | -2.0 |
| learned, general + benchmark text, lambda 2 | 0.114 | -2.7 ± 2.8 | -0.8 ± 2.3 | **-4.3 ± 2.4** | **-3.1 ± 1.4** | -0.9 ± 2.5 | **-26.0 ± 10.7** | -2.4 |
| random control of learned general, lambda 2 |  | **-28.2 ± 4.0** | **-16.2 ± 3.4** | **-42.2 ± 3.8** | **-32.9 ± 3.2** | **-19.6 ± 3.8** | **-60.0 ± 9.7** | -27.8 |
| random control of learned general + benchmark |  | **-27.8 ± 4.1** | **-17.2 ± 3.4** | **-42.2 ± 3.7** | **-33.2 ± 3.2** | **-20.0 ± 3.8** | **-60.0 ± 9.7** | -28.1 |

### Layers 12 to 31

| arm | active share | mmlu | arc_challenge | arc_easy | hellaswag | winogrande | gsm8k | mean of multiple choice |
|---|---|---|---|---|---|---|---|---|
| percentile p5/p95 |  | -0.7 ± 2.1 | -2.0 ± 2.3 | -0.6 ± 2.6 | **-1.7 ± 1.6** | **-5.6 ± 2.5** | **-30.0 ± 10.2** | -2.1 |
| percentile p3/p97 |  | -0.2 ± 2.3 | **-3.1 ± 2.6** | +0.3 ± 2.8 | **-4.0 ± 1.9** | **-6.3 ± 2.9** | **-41.0 ± 11.2** | -2.7 |
| learned, general text, lambda 2 | 0.090 | -0.1 ± 2.1 | -1.2 ± 2.2 | -0.6 ± 2.3 | **-2.0 ± 1.4** | -1.4 ± 2.4 | **-19.0 ± 11.0** | -1.1 |
| learned, general + benchmark text, lambda 2 | 0.089 | -1.6 ± 2.2 | **-3.3 ± 2.2** | -0.6 ± 2.4 | -1.1 ± 1.2 | -2.1 ± 2.3 | **-27.0 ± 9.6** | -1.7 |
| random control of learned general, lambda 2 |  | **-25.2 ± 3.8** | **-14.4 ± 3.2** | **-26.3 ± 3.8** | **-27.0 ± 3.0** | **-15.5 ± 3.4** | **-60.0 ± 9.7** | -21.7 |
| random control of learned general + benchmark |  | **-25.7 ± 3.8** | **-15.3 ± 3.3** | **-27.1 ± 3.8** | **-27.2 ± 3.1** | **-16.2 ± 3.5** | **-60.0 ± 9.7** | -22.3 |

### Layers 24 to 31

| arm | active share | mmlu | arc_challenge | arc_easy | hellaswag | winogrande | gsm8k | mean of multiple choice |
|---|---|---|---|---|---|---|---|---|
| percentile p5/p95 | 0.103 | -1.1 ± 1.2 | **-2.4 ± 1.8** | -0.5 ± 2.0 | -1.1 ± 1.4 | -0.9 ± 1.9 | -7.0 ± 9.8 | -1.2 |
| percentile p3/p97 | 0.061 | -0.2 ± 1.4 | -1.9 ± 2.0 | +0.2 ± 2.3 | **-1.8 ± 1.6** | **-3.7 ± 2.2** | **-16.0 ± 8.7** | -1.5 |
| learned, general text, lambda 2 | 0.050 | -1.1 ± 1.3 | **-2.0 ± 1.7** | -1.0 ± 1.9 | -0.6 ± 1.1 | +0.4 ± 1.7 | **-13.0 ± 7.7** | -0.9 |
| learned, general text, lambda 2, seed 1 | 0.050 | -0.4 ± 1.4 | **-1.8 ± 1.6** | -1.4 ± 1.9 | -1.0 ± 1.2 | -0.1 ± 1.7 | **-10.0 ± 8.6** | -0.9 |
| learned, general + benchmark text, lambda 2 | 0.048 | -0.1 ± 1.4 | -0.7 ± 1.8 | -0.3 ± 1.8 | **-1.6 ± 1.2** | -0.2 ± 1.7 | **-12.0 ± 8.5** | -0.6 |
| random control of learned general, lambda 2 |  | **-5.9 ± 2.5** | **-7.2 ± 2.8** | **-13.7 ± 3.3** | **-14.1 ± 2.6** | **-6.4 ± 2.9** | **-58.0 ± 10.1** | -9.5 |
| random control of learned general + benchmark |  | **-5.5 ± 2.5** | **-7.4 ± 2.8** | **-12.7 ± 3.2** | **-14.0 ± 2.6** | **-6.8 ± 2.9** | **-59.0 ± 10.1** | -9.3 |
