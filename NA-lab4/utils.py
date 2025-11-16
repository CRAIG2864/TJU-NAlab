"""
矩阵基础操作模块
提供矩阵和向量的基本运算功能
"""

import random


def create_matrix(rows, cols, init_value=0):
    """创建矩阵"""
    return [[init_value for _ in range(cols)] for _ in range(rows)]


def copy_matrix(matrix):
    """深拷贝矩阵"""
    return [row[:] for row in matrix]


def matrix_multiply(A, x):
    """矩阵向量乘法: Ax"""
    n = len(A)
    result = [0] * n
    for i in range(n):
        for j in range(n):
            result[i] += A[i][j] * x[j]
    return result


def vector_subtract(v1, v2):
    """向量减法: v1 - v2"""
    return [v1[i] - v2[i] for i in range(len(v1))]


def vector_norm(v):
    """计算向量的2-范数"""
    return sum(x**2 for x in v) ** 0.5


def print_matrix(matrix, title="Matrix", precision=4):
    """格式化打印矩阵"""
    print(f"\n{title}:")
    for row in matrix:
        print("  " + "  ".join(f"{val:>{precision+6}.{precision}f}" for val in row))
    print()


def print_vector(vector, title="Vector", precision=6):
    """格式化打印向量"""
    print(f"\n{title}:")
    for val in vector:
        print(f"  {val:.{precision}f}")
    print()


def generate_random_matrix(n, min_val=-10, max_val=10):
    """生成随机方阵"""
    matrix = create_matrix(n, n)
    for i in range(n):
        for j in range(n):
            matrix[i][j] = random.uniform(min_val, max_val)
    return matrix


def generate_random_vector(n, min_val=-10, max_val=10):
    """生成随机非零向量"""
    vector = [random.uniform(min_val, max_val) for _ in range(n)]
    # 确保至少有一个非零元素
    if all(abs(v) < 1e-10 for v in vector):
        vector[0] = random.uniform(1, max_val)
    return vector


def print_augmented_matrix(matrix, title="Augmented Matrix", precision=4):
    """打印增广矩阵（带分隔线）"""
    print(f"\n{title}:")
    n = len(matrix)
    for i in range(n):
        row_str = "  "
        for j in range(n):
            row_str += f"{matrix[i][j]:>{precision+6}.{precision}f}  "
        row_str += "| "
        row_str += f"{matrix[i][n]:>{precision+6}.{precision}f}"
        print(row_str)
    print()

