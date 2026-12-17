# Clinical fusion

Run: `runs\tcga\main\20261207-234329_tcga_phikon`

| Model | Development AUC (95% CI) | Test AUC (95% CI) |
|---|---|---|
| clinical only | 0.644 (0.603–0.686) | 0.545 (0.461–0.630) |
| image only | 0.687 (0.646–0.730) | 0.579 (0.487–0.669) |
| clinical + image | 0.681 (0.641–0.720) | 0.573 (0.486–0.657) |

| Paired ΔAUC | Development | Test |
|---|---|---|
| combined − clinical | +0.037 (+0.009…+0.066), p=0.007 | +0.028 (-0.016…+0.074), p=0.233 |
| combined − image | -0.006 (-0.037…+0.023), p=0.708 | -0.006 (-0.066…+0.058), p=0.859 |
