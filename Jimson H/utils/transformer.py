import numpy as np

def angle_transform(X):
    # X is assumed to be a 2D numpy array with shape (n_samples, 1)
    radians = np.deg2rad(X.astype(float))
    sin_component = np.sin(radians)
    cos_component = np.cos(radians)
    # Concatenate the sine and cosine features along the second axis.
    return np.hstack([sin_component, cos_component])