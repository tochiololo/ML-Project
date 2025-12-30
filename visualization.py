import matplotlib.pyplot as plt
import seaborn as sns

def plot_data(X,y):
    """
    Plot data points.

    Params
    --------
    X - A (m, n) shaped array containing the features.
    y - A (m,) shaped array containing the class labels.

    Returns
    --------
    plt - The plot object.
    """
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='tab20', s = 5)
    plt.title('Circle Data Points (Raw)')
    plt.show()

def plot_clusters(X, labels, centroids=None):
    """
    Plot clustered data points.

    Params
    --------
    X - A (m, n) shaped array containing the features.
    labels - A (m,) shaped array containing the cluster labels.
    centroids - A (K, n) shaped array containing the cluster centroids.

    Returns
    --------
    plt - The plot object.
    """
    plt.scatter(X[:,0], X[:,1], c=labels, cmap='tab20', s=5)
    if centroids is not None:
        plt.scatter(centroids[:,0], centroids[:,1], c='red', marker='x', s=50)
    plt.title("KMeans Clustering Results")
    plt.show()

def plot_confusion_matrix(cm, title):
     """
    Plot confusion matrix.

     Params
     --------
     cm - Confusion matrix array.
     class_names - List of class names.

     Returns
     --------
     plt - The plot object.
     """
     sns.heatmap(cm, annot = False, fmt='d', cmap = 'Blues')
     plt.title(title) 
     plt.xlabel('Predicted')
     plt.ylabel('Actual')
     plt.show()

def plot_noise():
    """
    Plot noise distribution.

    Returns
    --------
    plt - The plot object.
    """
    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    accuracies = [0.95, 0.9, 0.85, 0.75, 0.6, 0.5]  # Example accuracies

    plt.plot(noise_levels, accuracies, marker='o')
    plt.title('Effect of Noise on Model Accuracy')
    plt.xlabel('Noise Level')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    plt.grid()
    plt.show()