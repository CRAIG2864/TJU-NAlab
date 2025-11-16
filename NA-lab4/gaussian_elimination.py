"""
列主元高斯消元法模块
实现Gaussian Elimination with Partial Pivoting
"""

from utils import copy_matrix, create_matrix


def gaussian_elimination_with_pivoting(A, b):
    """
    列主元高斯消元法求解 Ax = b
    
    参数:
        A: n×n 系数矩阵
        b: n×1 右端向量
    
    返回:
        x: 解向量
        augmented_matrix: 消元后的增广矩阵
    """
    n = len(A)
    
    # 构造增广矩阵 [A|b]
    augmented = create_matrix(n, n + 1)
    for i in range(n):
        for j in range(n):
            augmented[i][j] = A[i][j]
        augmented[i][n] = b[i]
    
    # 前向消元
    forward_elimination(augmented, n)
    
    # 回代求解
    x = back_substitution(augmented, n)
    
    return x, augmented


def find_pivot_row(matrix, col, start_row):
    """
    在指定列中寻找主元（绝对值最大的元素）
    
    参数:
        matrix: 增广矩阵
        col: 当前列索引
        start_row: 起始行索引
    
    返回:
        主元所在的行索引
    """
    n = len(matrix)
    max_val = abs(matrix[start_row][col])
    max_row = start_row
    
    for i in range(start_row + 1, n):
        if abs(matrix[i][col]) > max_val:
            max_val = abs(matrix[i][col])
            max_row = i
    
    return max_row


def swap_rows(matrix, row1, row2):
    """交换矩阵的两行"""
    matrix[row1], matrix[row2] = matrix[row2], matrix[row1]


def forward_elimination(matrix, n):
    """
    前向消元过程
    
    参数:
        matrix: 增广矩阵
        n: 方程组维数
    """
    EPSILON = 1e-10
    
    for k in range(n):
        # 选择列主元
        pivot_row = find_pivot_row(matrix, k, k)
        
        # 检查是否奇异
        if abs(matrix[pivot_row][k]) < EPSILON:
            raise ValueError(f"矩阵奇异或接近奇异（第 {k} 列主元过小）")
        
        # 行交换
        if pivot_row != k:
            swap_rows(matrix, k, pivot_row)
        
        # 消元操作
        for i in range(k + 1, n):
            factor = matrix[i][k] / matrix[k][k]
            for j in range(k, n + 1):
                matrix[i][j] -= factor * matrix[k][j]


def back_substitution(matrix, n):
    """
    回代求解
    
    参数:
        matrix: 上三角增广矩阵
        n: 方程组维数
    
    返回:
        解向量 x
    """
    x = [0] * n
    
    # 从最后一行开始
    for i in range(n - 1, -1, -1):
        x[i] = matrix[i][n]  # b[i]
        for j in range(i + 1, n):
            x[i] -= matrix[i][j] * x[j]
        x[i] /= matrix[i][i]
    
    return x

