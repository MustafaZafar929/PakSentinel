import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from pathlib import Path
from matplotlib.colors import ListedColormap

def evaluate_polynomial_lr(X_train, y_train, X_test, y_test, full_n_features, out_dir: Path):
    """
    1. Reduce TF-IDF to 2D with PCA.
    2. Apply degree 1, 2, 3 polynomial features.
    3. Train Logistic Regression.
    4. Plot decision boundaries.
    5. Report metrics.
    6. Compute feature space size for degree-2 on full TF-IDF.
    """
    # 1. PCA to 2D
    # Since PCA requires dense matrix and TF-IDF can be sparse, we use TruncatedSVD or convert to dense.
    # However, PCA on dense is requested. We convert the sparse matrix to dense array.
    if hasattr(X_train, "toarray"):
        X_train_dense = X_train.toarray()
        X_test_dense = X_test.toarray()
    else:
        X_train_dense = X_train
        X_test_dense = X_test

    pca = PCA(n_components=2, random_state=42)
    X_train_2d = pca.fit_transform(X_train_dense)
    X_test_2d = pca.transform(X_test_dense)
    
    # Label encoding for plotting
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    degrees = [1, 2, 3]
    results = []

    # Setup plot for decision boundaries
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Create meshgrid for plotting
    h = .02  # step size in the mesh
    x_min, x_max = X_train_2d[:, 0].min() - 1, X_train_2d[:, 0].max() + 1
    y_min, y_max = X_train_2d[:, 1].min() - 1, X_train_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
                         
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])

    for idx, degree in enumerate(degrees):
        poly = PolynomialFeatures(degree=degree)
        X_train_poly = poly.fit_transform(X_train_2d)
        X_test_poly = poly.transform(X_test_2d)
        
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_train_poly, y_train_enc)
        
        y_train_pred = clf.predict(X_train_poly)
        y_test_pred = clf.predict(X_test_poly)
        
        train_acc = accuracy_score(y_train_enc, y_train_pred)
        test_acc = accuracy_score(y_test_enc, y_test_pred)
        f1 = f1_score(y_test_enc, y_test_pred, average='weighted')
        
        results.append({
            'Degree': degree,
            'Train Accuracy': train_acc,
            'Test Accuracy': test_acc,
            'Weighted F1': f1
        })
        
        # Plot decision boundary
        ax = axes[idx]
        grid_poly = poly.transform(np.c_[xx.ravel(), yy.ravel()])
        Z = clf.predict(grid_poly)
        Z = Z.reshape(xx.shape)
        
        ax.pcolormesh(xx, yy, Z, cmap=cmap_light, shading='auto')
        ax.scatter(X_train_2d[:, 0], X_train_2d[:, 1], c=y_train_enc, cmap=cmap_bold,
                   edgecolor='k', s=20)
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        ax.set_title(f"Decision Boundary (Degree {degree})")

    plt.tight_layout()
    plt.savefig(out_dir / 'polynomial_decision_boundaries.png', dpi=180)
    plt.close()
    
    # Compute feature space size for degree-2 on full TF-IDF
    # Formula for degree 2 with n features: n + n*(n+1)/2 + 1 (including bias)
    # The PolynomialFeatures also includes combinations. 
    # The exact number is (n+2)! / (n! * 2!) for degree=2.
    # Which simplifies to (n+2)(n+1)/2.
    n = full_n_features
    degree2_features = (n + 2) * (n + 1) // 2
    
    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(out_dir / 'polynomial_metrics.csv', index=False)
    
    return metrics_df, degree2_features

