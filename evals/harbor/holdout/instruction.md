Use Umriss to evaluate a forecast for a library board. Two branches each surveyed 100 visitors. These are observed group counts, not model outputs.

| Branch (job_id) | support_id | Borrowed a book (borrow) | Used Wi-Fi (wifi) | Attended an event (event) |
| --- | --- | --- | --- | --- |
| north | 1 | 80 | 30 | 40 |
| south | 2 | 20 | 70 | 80 |

The citywide Yes shares were 65% for borrow and 40% for wifi. Hold out event completely from fitting. The board later measured 58% Yes for event. Each item is binary, ordered Yes (1), No (2). Fit the branch mixture with rho 0.001, then compare the event forecast to that later measurement.

Save the inputs, native Umriss fit outputs and a summary.json under /study/submission. Use tag library and the item IDs above. In summary.json report forecast_yes, observed_yes and absolute_error as proportions. Explain the direction of the error. Use all the supplied counts. Do not run survey models, export jobs, install packages or access the network.
