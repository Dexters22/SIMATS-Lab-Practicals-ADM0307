from sklearn.mixture import GaussianMixture
from sklearn.datasets import make_blobs

# Generate dataset
X, _ = make_blobs(n_samples=200, centers=3, random_state=42)

# GMM model
model = GaussianMixture(n_components=3, random_state=42)
model.fit(X)

# Predict cluster labels
labels = model.predict(X)

print("Cluster Labels:", labels[:10])
