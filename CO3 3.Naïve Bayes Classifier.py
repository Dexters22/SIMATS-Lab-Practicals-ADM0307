import numpy as np

# Dataset
X = np.array([[1, 1],
              [1, 0],
              [0, 1],
              [0, 0]])

y = np.array(['Yes', 'Yes', 'No', 'No'])

# Unique classes
classes = np.unique(y)

# Calculate priors and likelihoods
priors = {}
likelihood = {}

for c in classes:
    X_c = X[y == c]
    priors[c] = len(X_c) / len(X)
    likelihood[c] = np.mean(X_c, axis=0)

# Test sample
x_test = np.array([1, 1])

# Posterior calculation
posteriors = {}
for c in classes:
    posteriors[c] = priors[c] * np.prod(likelihood[c] ** x_test)

# Prediction
prediction = max(posteriors, key=posteriors.get)
print("Prediction:", prediction)
