# E-Commerce Recommendation and Experimentation

This project evaluates top-10 recommendations for the next observed basket and segments existing customers in SQL. A browser dashboard compares customers with and without purchase history. A separate generated A/B experiment demonstrates conversion analysis.

![Held-out next-basket recall by customer history](reports/figures/ranking.png)

## Data and protocol

The [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii) records transactions at a UK online retailer. This study uses the 2010–2011 worksheet. Credit Daqing Chen and UCI under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source ZIP is hash-verified. After excluding missing customer IDs, non-positive quantities and prices, cancellations and administrative codes, 396,337 of 541,910 lines remain.

The training set stops before 1 October 2011. The target is each customer's first complete purchased basket on or after that date. SVD operates on the sparse binary customer–product matrix. The popularity reference uses unique historical customer counts. The repeat-purchase reference ranks items by how many historical invoices contain them. Cold-start customers receive the same popularity fallback in all comparisons. Previously purchased products are eligible because the target explicitly includes repeat purchases. New products count toward the full target denominator.

## Measured ranking

| Customer group | Method | Recall@10 | nDCG@10 |
| --- | --- | ---: | ---: |
| 1,838 with history | Popularity | 3.22% | 0.070 |
| 1,838 with history | Collaborative SVD | 11.22% | 0.208 |
| 1,838 with history | Repeat purchase | 14.18% | 0.244 |
| 721 without history | Popularity fallback | 3.13% | 0.067 |

Repeat purchase yields the highest held-out ranking scores in this cohort. The benchmark measures how well historical behavior predicts basket contents. Stock availability, exposure, discounts and incremental purchase effects are unavailable.

- [SQL segments](reports/figures/rfm.png) summarize recency, repeat frequency and historical spending.
- [Interaction matrix](reports/figures/interaction-matrix.png) illustrates sparsity among high-activity customers and items.
- [Weekly product sales](reports/figures/gross-sales.png) show the shape of the pre-cutoff observation window.
- [Simulated funnel](reports/figures/simulated-funnel.png) and [uncertainty](reports/figures/simulated-uncertainty.png) illustrate a hypothetical experiment. Its 0.375 percentage point difference and approximate interval of −0.180 to +0.930 percentage points come entirely from generated outcomes.

## Reproduce

~~~powershell
python -m pip install -r requirements.txt
python study.py
python -m pytest -q
python -m http.server 8760 --bind 127.0.0.1
~~~

Open dashboard.html on that local server. The [aggregate report](reports/metrics.json) is independent of the raw workbook. Individual customer histories stay local. [Executed notebook](notebooks/analysis.ipynb) · [Dashboard capture](reports/figures/dashboard.png)

<!-- RELEASE-GALLERY -->

## Architecture and technologies

Python derives purchase histories, SQLite calculates recency-frequency-monetary segments, and an offline JavaScript dashboard compares ranking cohorts.

## Visualizations

![Gross sales](reports/figures/gross-sales.png)

![Interaction matrix](reports/figures/interaction-matrix.png)

![Ranking](reports/figures/ranking.png)

![Rfm](reports/figures/rfm.png)

![Simulated funnel](reports/figures/simulated-funnel.png)

![Simulated uncertainty](reports/figures/simulated-uncertainty.png)

[Executed notebook](notebooks/analysis.ipynb) · [Evaluation metrics](reports/metrics.json) · [Local QA](reports/QA.md)

## Application demo

Open [the offline dashboard](dashboard.html) and compare the active and cold-start cohorts.

![Dashboard in Microsoft Edge](reports/figures/dashboard.png)

## Future improvements

Evaluate prospectively with time-aware catalog availability and measure uncertainty over additional cohorts.
