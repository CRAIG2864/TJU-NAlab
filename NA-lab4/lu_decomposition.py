"""
LU分解法模块
实现LU Decomposition (Doolittle方法)
"""

from utils import create_matrix


def lu_decomposition(A):
    """
    对矩阵进行LU分解（Doolittle方法）
    
    参数:
        A: n×n 系数矩阵
    
    返回:
        L: 下三角矩阵（对角线为1）
        U: 上三角矩阵
    """
    n = len(A)
    L = create_matrix(n, n)
    U = create_matrix(n, n)
    
    # Doolittle分解: A = LU
    # L的对角线元素为1
    for i in range(n):
        L[i][i] = 1.0
    
    # 计算U的第一行
    for j in range(n):
        U[0][j] = A[0][j]
    
    # 计算L的第一列
    for i in range(1, n):
        if abs(U[0][0]) < 1e-10:
            raise ValueError("矩阵奇异或接近奇异")
        L[i][0] = A[i][0] / U[0][0]
    
    # 计算其余元素
    for i in range(1, n):
        # 计算U的第i行
        for j in range(i, n):
            sum_val = 0
            for k in range(i):
                sum_val += L[i][k] * U[k][j]
            U[i][j] = A[i][j] - sum_val
        
        # 计算L的第i列
        for j in range(i + 1, n):
            sum_val = 0
            for k in range(i):
                sum_val += L[j][k] * U[k][i]
            if abs(U[i][i]) < 1e-10:
                raise ValueError(f"矩阵奇异或接近奇异（U[{i}][{i}]过小）")
            L[j][i] = (A[j][i] - sum_val) / U[i][i]
    
    return L, U


def solve_with_lu(L, U, b):
    """
    使用LU分解求解方程组
    
    参数:
        L: 下三角矩阵
        U: 上三角矩阵
        b: 右端向量
    
    返回:
        解向量 x
    """
    # 第一步: 前向替换求解 Ly = b
    y = forward_substitution(L, b)
    
    # 第二步: 回代求解 Ux = y
    x = back_substitution(U, y)
    
    return x


def forward_substitution(L, b):
    """
    前向替换求解 Ly = b
    
    参数:
        L: 下三角矩阵
        b: 右端向量
    
    返回:
        解向量 y
    """
    n = len(L)
    y = [0] * n
    
    for i in range(n):
        y[i] = b[i]
        for j in range(i):
            y[i] -= L[i][j] * y[j]
        y[i] /= L[i][i]
    
    return y


def back_substitution(U, y):
    """
    回代求解 Ux = y
    
    参数:
        U: 上三角矩阵
        y: 右端向量
    
    返回:
        解向量 x
    """
    n = len(U)
    x = [0] * n
    
    for i in range(n - 1, -1, -1):
        x[i] = y[i]
        for j in range(i + 1, n):
            x[i] -= U[i][j] * x[j]
        x[i] /= U[i][i]
    
    return x

