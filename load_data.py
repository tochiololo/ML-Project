import numpy as np
import pandas as pd

def load_circles():
    """
    Load circles project data.

    Params
    --------

    Returns
    --------
    X -  A (10000, 2) shaped array containing the features.
    y - A (10000,) shaped 1-D array containing the class labels.
    circles - The original dataframe.
    """

    circles = pd.read_csv('../data/circles.txt', sep=',')
    X = circles[['x', 'y']].to_numpy()
    y = circles['class'].to_numpy()

    return X, y, circles
