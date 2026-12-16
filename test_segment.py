import pandas as pd
from segment import features, profile

sample = pd.DataFrame([
    [1, 'A', '2025-01-01', 2, 4, 'item'],
    [1, 'A', '2025-01-01', 1, 3, 'item'],
    [1, 'B', '2025-01-02', 1, 5, 'item'],
    [1, 'C', '2025-01-10', -1, 5, 'return'],
    [2, 'D', '2025-01-04', 3, 1, 'item'],
    [3, 'E', '2025-01-03', 2, 0, 'free'],
    [None, 'F', '2025-01-05', 1, 9, 'item']
], columns=['CustomerID', 'InvoiceNo', 'InvoiceDate', 'Quantity', 'UnitPrice', 'Description'])
rfm = features(sample)
assert rfm.loc[1].tolist() == [3, 2, 16]
assert rfm.loc[2].tolist() == [1, 1, 3]
assert len(rfm) == 2
assert profile(rfm, k=2).Customers.tolist() == [1, 1]
print('Recency, distinct invoices, positive spend and segment sizes passed.')
