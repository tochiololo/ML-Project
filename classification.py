import numpy as np
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

def get_models():
    """ 
    Create a dictionary of different classifiers.
    Params
    --------

    Returns
    model_dict - A dictionary containing classification models.
    """
    model_dict = {
        'SVC': SVC(kernel='rbf', gamma='scale', C=5, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42)
    }

    return model_dict

def train_models(model, X_train, y_train):
    """ 
    Trains each model in the dictionary and creates a dictionary of trained models.

    Params
    --------
    model - A dictionary containing classification models.
    X_train - A (m_train, n) shaped array containing the training features.
    y_train - A (m_train,) shaped array containing the training class labels.

    Returns
    ---------
    trained_models - A dictionary containing trained classification models.
    """

    trained_models = {}

    for name, model in get_models().items():
        model.fit(X_train, y_train)
        trained_models[name] = model

    return trained_models

import time
from sklearn.metrics import accuracy_score, mean_squared_error, confusion_matrix

def evaluate_model(model, X_train, y_train, X_test, y_test):
    """ 
    Evaluate a trained classifier on the data.

    Params
    --------
    model - A trained classifier.
    X_train - A (m_train, n) shaped array containing the training features.
    y_train - A (m_train,) shaped array containing the training class labels.
    X_test - A (m_test, n) shaped array containing the testing features.
    y_test - A (m_test,) shaped array containing the testing class labels.

    Returns
    --------
     results - A dictionary containing evaluation metrics for one trained model.
    """

    start = time.time()
    model.fit(X_train, y_train)
    end = time.time()

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    cm = confusion_matrix(y_test, y_pred)

    results = {
        'training_time': end - start,
        'accuracy': accuracy,
        'rmse': rmse,
        'confusion_matrix': cm,
        }

    return results

