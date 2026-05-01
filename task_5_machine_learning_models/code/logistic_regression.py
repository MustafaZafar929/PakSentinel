import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from pathlib import Path

def train_lr_variants(X_train, y_train, X_test, y_test, feature_names, classes, out_dir: Path):
    """
    Trains LR with L1, L2, and ElasticNet.
    Plots ROC curves.
    Extracts top 20 features for L2.
    """
    # Create models
    models = {
        'L1': LogisticRegression(penalty='l1', solver='liblinear', C=1.0, max_iter=500, random_state=42),
        'L2': LogisticRegression(penalty='l2', solver='lbfgs', C=1.0, max_iter=500, random_state=42),
        'ElasticNet': LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, C=1.0, max_iter=500, random_state=42)
    }

    # Binarize labels for ROC
    y_test_bin = label_binarize(y_test, classes=classes)
    n_classes = len(classes)

    plt.figure(figsize=(10, 8))
    
    colors = ['blue', 'red', 'green']
    
    results = {}

    for (name, model), color in zip(models.items(), colors):
        model.fit(X_train, y_train)
        y_score = model.predict_proba(X_test)
        
        # Micro-average ROC curve and ROC area
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
            
            # Plot per-class ROC
            plt.plot(fpr[i], tpr[i], color=color, lw=2, alpha=0.5,
                     label=f'{name} (Class: {classes[i]}) AUC = {roc_auc[i]:.2f}')

        # Save model for evaluation
        results[name] = model

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves for Logistic Regression Variants (L1, L2, ElasticNet)')
    plt.legend(loc="lower right", fontsize='small')
    plt.tight_layout()
    plt.savefig(out_dir / 'lr_roc_curves.png', dpi=180)
    plt.close()

    # Extract Top 20 features for L2
    l2_model = results['L2']
    feature_rows = []
    
    # If binary classification, coef_ has shape (1, n_features)
    # If multiclass, coef_ has shape (n_classes, n_features)
    if l2_model.coef_.shape[0] == 1:
        # Binary classification
        coef = l2_model.coef_[0]
        # Positive class
        top_positive_idx = np.argsort(coef)[-20:][::-1]
        for idx in top_positive_idx:
            feature_rows.append({"Class": classes[1], "Feature": feature_names[idx], "Weight": coef[idx]})
        # Negative class
        top_negative_idx = np.argsort(coef)[:20]
        for idx in top_negative_idx:
            feature_rows.append({"Class": classes[0], "Feature": feature_names[idx], "Weight": coef[idx]})
    else:
        # Multiclass classification
        for i, class_name in enumerate(classes):
            coef = l2_model.coef_[i]
            top_idx = np.argsort(coef)[-20:][::-1]
            for idx in top_idx:
                feature_rows.append({"Class": class_name, "Feature": feature_names[idx], "Weight": coef[idx]})

    df_features = pd.DataFrame(feature_rows)
    df_features.to_csv(out_dir / 'l2_top_20_features.csv', index=False)
    
    return results

