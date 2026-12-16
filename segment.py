"""Build customer features from positive retail purchases."""
from pathlib import Path
import sys

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def features(frame):
    clean = frame.dropna(subset=['CustomerID', 'Description', 'InvoiceNo', 'InvoiceDate'])
    clean = clean.loc[(clean.Quantity > 0) & (clean.UnitPrice > 0)].copy()
    if clean.empty:
        raise ValueError('No eligible purchases')
    clean['InvoiceDate'] = pd.to_datetime(clean.InvoiceDate)
    clean['Spend'] = clean.Quantity * clean.UnitPrice
    cutoff = clean.InvoiceDate.max() + pd.Timedelta(days=1)
    result = clean.groupby('CustomerID').agg(
        Recency=('InvoiceDate', lambda dates: (cutoff - dates.max()).days),
        Frequency=('InvoiceNo', 'nunique'),
        Monetary=('Spend', 'sum')
    )
    return result.round({'Monetary': 2})


def profile(customers, k=4):
    if len(customers.drop_duplicates()) < k:
        raise ValueError('Need at least k distinct customer profiles')
    matrix = StandardScaler().fit_transform(customers)
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(matrix)
    groups = customers.groupby(labels)
    summary = groups.mean().round(2)
    summary.insert(0, 'Customers', groups.size())
    assert summary.Customers.sum() == len(customers)
    return summary.sort_values('Monetary', ascending=False)


if __name__ == '__main__':
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('Customer Segmentation.csv')
    print(profile(features(pd.read_csv(path, encoding='latin1'))).to_string())
