from sklearn.datasets import make_classification
import pandas as pd

# Generate a binary classification dataset
X, y = make_classification(n_samples=100, n_features=2, n_classes=2, random_state=1)
df = pd.DataFrame(X, columns=['f1', 'f2'])
df['label'] = y
df.to_csv('binary_data.csv', index=False)