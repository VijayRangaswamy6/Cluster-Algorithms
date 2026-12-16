# Customer segmentation from retail invoices

**4,338 customer profiles · Recency, frequency and monetary value · K-means**

The [original notebook](Customer%20Segmentation%20Using%20Clustering%20Algorithms.ipynb) groups retail customers using three purchase signals. The highest-spending group placed an average of 82.54 orders, compared with 1.55 for the least frequent group.

## What separates the groups?

These are **means from the saved notebook output**. Spend uses the dataset's original units. The labels describe behaviour during the observation window.

| Cluster | Days since purchase | Distinct invoices | Positive spend |
|---|---:|---:|---:|
| 2 | 7.38 | 82.54 | 127,338.31 |
| 3 | 15.50 | 22.33 | 12,709.09 |
| 0 | 43.70 | 3.68 | 1,359.05 |
| 1 | 248.08 | 1.55 | 480.62 |

A useful follow-up would compare repeat purchase rates in a later period. The table alone cannot establish loyalty, profitability or whether a discount would change customer behaviour.

## How the features work

- **Recency** counts whole days between the latest purchase and a reference timestamp one day after the final eligible invoice.
- **Frequency** counts distinct invoices. Multiple items in one basket count once.
- **Monetary value** sums quantity times unit price. Filtering returns and free items means spend is gross positive purchase value.

The notebook explores 2–10 clusters with inertia and silhouette scores, then selects four for interpretation. Standardisation puts each feature on a comparable scale. High spenders can still strongly influence the cluster centres.

## Try it

Run the included checks without a customer dataset in a fresh environment.

```sh
python -m pip install pandas==3.0.1 scikit-learn==1.8.0
python test_segment.py
```

For your own transactions, run `python segment.py "Customer Segmentation.csv"`. The original transaction file is absent. Supply a Latin-1 CSV with CustomerID, Description, InvoiceNo, InvoiceDate, Quantity and UnitPrice. Use unambiguous dates such as 2025-01-31.

[segment.py](segment.py) drops incomplete customer, invoice, date or description fields and fixes the number of K-means initialisations at ten. New runs can assign different cluster IDs or centres. Compare the characteristics and counts of each group rather than relying on its number.
