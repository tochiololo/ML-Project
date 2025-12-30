import numpy as np

from sklearn.cluster import KMeans

def run_kmeans(X, K):
    """ 
    Perform K-means clustering.

    Params
    --------
    X - A (m, n) shaped array containing the features.
    K - The number of clusters.
    num_iters - The number of iterations to run K-means.

    Returns
    ---------
    labels - A (m,) shaped array containing the index of the cluster each example belongs to.
    centroids - A (K, n) shaped array containing the cluster centroids.
    """
    kmeans = KMeans(n_clusters=K, random_state=42)
    kmeans.fit(X)

    labels = kmeans.labels_
    centroids = kmeans.cluster_centers_
    
    
    return labels, centroids