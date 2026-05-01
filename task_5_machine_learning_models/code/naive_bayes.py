import numpy as np

class MultinomialNaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_log_prior_ = None
        self.feature_log_prob_ = None
        self.classes_ = None

    def fit(self, X, y):
        # Ensure y is an array
        y = np.array(y)
        self.classes_ = np.unique(y)
        
        n_samples, n_features = X.shape
        n_classes = len(self.classes_)
        
        self.class_log_prior_ = np.zeros(n_classes, dtype=np.float64)
        self.feature_log_prob_ = np.zeros((n_classes, n_features), dtype=np.float64)
        
        for idx, c in enumerate(self.classes_):
            # Find indices of samples belonging to class c
            c_indices = (y == c)
            
            # Prior probability: log(P(c))
            self.class_log_prior_[idx] = np.log(np.sum(c_indices) / n_samples)
            
            # Sum of features for class c (works for BoW and TF-IDF)
            # X[c_indices] is a sparse matrix if X is sparse
            # .sum(axis=0) returns a matrix (1, n_features)
            c_feature_counts = np.asarray(X[c_indices].sum(axis=0)).ravel()
            
            # Apply Laplace smoothing
            smoothed_fc = c_feature_counts + self.alpha
            smoothed_cc = np.sum(smoothed_fc)
            
            # Log probability: log(P(w|c))
            self.feature_log_prob_[idx, :] = np.log(smoothed_fc / smoothed_cc)
            
        return self

    def predict_log_proba(self, X):
        # X shape: (n_samples, n_features)
        # feature_log_prob_ shape: (n_classes, n_features)
        # The dot product calculates the sum of log(P(w|c)) * word_count for each class
        # (n_samples, n_classes)
        log_prob = (X @ self.feature_log_prob_.T) + self.class_log_prior_
        return log_prob

    def predict_proba(self, X):
        log_prob = self.predict_log_proba(X)
        # Convert log probabilities back to probabilities safely to avoid underflow
        # Subtract max for numerical stability
        log_prob_max = np.max(log_prob, axis=1, keepdims=True)
        prob = np.exp(log_prob - log_prob_max)
        # Normalize so that probabilities sum to 1
        return prob / np.sum(prob, axis=1, keepdims=True)

    def predict(self, X):
        log_prob = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_prob, axis=1)]

