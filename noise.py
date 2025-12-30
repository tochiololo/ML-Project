import numpy as np
import pandas as pd

from classification import evaluate_model

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def add_noise(X, std, random_state=None):
    """
    Add Gaussian noise to data.

    Params
    --------
    X - A (m, n) shaped array containing the features.
    Returns
    std - The standard deviation of the Gaussian noise to add.
    random_state - Seed for reproducibility.

    Returns
    ---------
   X_noise - An array of the same shape as X with added noise.
    """
    
    rng = np.random.default_rng(random_state)

    noise = rng.normal(0, std, X.shape)
    X_noise = X + noise

    return X_noise


def noise_experiment(models, X, y, noise_levels, test_size=0.2, random_state=42, scale=True):
    """
    For each noise std in noise_levels, create noisy X, split, (optionally scale),
    train each model and return a DataFrame with accuracy & rmse.

    Params
    --------
    models - A dictionary of model name to sklearn model instances.
    X - A (m, n) shaped array containing the features.
    y - A (m,) shaped array containing the labels.
    noise_levels - A list of standard deviations for the Gaussian noise.
    test_size - Proportion of data to use as test set.
    random_state - Seed for reproducibility.

    Returns
    ---------
    noisy_results_df - A dataframe with columns of evaluation metrics for each model and noise level.
    """
    noisy_results = []
    for std in noise_levels:
        X_noisy = add_noise(X, std=std, random_state=random_state)
        
        X_train, X_test, y_train, y_test = train_test_split(X_noisy, y, test_size=test_size, random_state=random_state, stratify=y)

        if scale: #needed for KNN and SVC
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        for name, model in models.items():
            metrics = evaluate_model(model, X_train, y_train, X_test, y_test)

            cm = metrics.pop("confusion_matrix")
            
            noisy_results.append({
                "model": name,
                "noise_std": std,
                "accuracy": metrics["accuracy"],
                "rmse": metrics["rmse"],
                "training_time": metrics["training_time"],
                "confusion_matrix": cm
            })
    noisy_results_df = pd.DataFrame(noisy_results)

    return noisy_results_df