import math
import numpy as np

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    # Your code here
    features_new = np.array(features)
    weights_new = np.array(weights)
    mat = features_new @ weights_new
    bias_matrix = np.array(bias)
    mat = mat + bias_matrix
    activations = []
    mse = 0
    for i in range(len(mat)):
        activation = 1/(1+np.exp(-mat[i]))
        mse += (labels[i] - activation) ** 2
        activations.append(activation)

    mse = mse/len(mat)

    return activations, mse