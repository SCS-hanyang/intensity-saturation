"""EDM2 Frechet formula compatible with both old and new SciPy sqrtm APIs."""
import numpy as np
from scipy.linalg import sqrtm

def frechet_distance(mu_a, sigma_a, mu_b, sigma_b):
    # sqrtm's deprecated disp argument was removed in the installed SciPy.
    s=sqrtm(np.dot(sigma_a,sigma_b))
    return float(np.real(np.square(mu_a-mu_b).sum()+np.trace(sigma_a+sigma_b-2*s)))
