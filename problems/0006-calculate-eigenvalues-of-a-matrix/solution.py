import numpy as np
import sympy as sp

def calculate_eigenvalues(matrix: list[list[float|int]]) -> list[float]:
    dim = len(matrix)
    if(dim != len(matrix[0])):
        return -1

    x = sp.Symbol('x')

    matrix = sp.Matrix(matrix)
    lambda_mat = sp.eye(dim)

    det_mat = matrix - x * lambda_mat
    poly = det_mat.det()

    eigenvalues = sp.roots(poly, x)
    eig_list = []
    for root, count in eigenvalues.items():
        for _ in range(count):
            eig_list.append(float(root))

    eig_sorted = sorted(eig_list, reverse=True)

    return eig_sorted