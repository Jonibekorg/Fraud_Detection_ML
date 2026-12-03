# Error analysis at the 1% review budget

Winning detector on val.csv: Isolation Forest, features V17, V14, V12, V11, V10, V16, V4, V3.

Threshold = 0.604865. That flags 100 of 10,000 rows.

|  | Predicted normal | Predicted alert |
| --- | ---: | ---: |
| Actual normal | 9,892 | 59 |
| Actual fraud | 8 | 41 |

Precision@1% = 0.41. Recall@1% = 0.84.

## Missed frauds

These 8 frauds scored below the cutoff. V17, V14, and V12 sit near 0, inside the normal cloud. Amounts are ordinary. A single-row model cannot see card history, so a fraud that looks like a normal PCA vector gets a low score.

| Id | Amount | V17 | V14 | V12 | score |
| --- | ---: | ---: | ---: | ---: | ---: |
| 179224 | 4.49 | 0.654 | -0.658 | 0.282 | 0.387 |
| 129256 | 290.18 | -0.057 | 0.016 | -0.614 | 0.392 |
| 132289 | 7.58 | 0.602 | -1.168 | -0.460 | 0.415 |
| 165468 | 311.91 | 0.537 | -0.831 | -0.814 | 0.418 |
| 192671 | 5.09 | 1.326 | -1.635 | -0.658 | 0.440 |
| 111714 | 357.95 | 1.468 | -2.333 | 0.483 | 0.475 |
| 140863 | 1.00 | -0.122 | 1.571 | -2.778 | 0.538 |
| 135321 | 635.10 | 0.811 | 1.268 | -2.854 | 0.564 |

## False alarms

Honest rows with extreme V values, sometimes a large amount, are isolated early. Most of the 100 alerts are still honest customers. The score orders the queue. It does not block a card.

Caught frauds are mostly small amounts with strongly negative V17, V14, and V12. The amount-only baseline PR-AUC is 0.0065.
