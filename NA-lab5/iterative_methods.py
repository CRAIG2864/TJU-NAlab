"""
数值分析实验5 - 迭代法求解线性方程组
纯Python实现（不使用NumPy等数值计算库）

实现算法：
1. 高斯-塞德尔迭代（Gauss-Seidel Iteration）
2. SOR迭代（Successive Over-Relaxation）
"""

import math

# ============== 基础工具函数 ==============

def vector_norm(v):
    """计算向量的2-范数（欧几里得范数）"""
    try:
        sum_sq = sum(x**2 for x in v)
        if sum_sq > 1e100:  # 检测是否过大
            return float('inf')
        return math.sqrt(sum_sq)
    except (OverflowError, ValueError):
        return float('inf')


def vector_subtract(v1, v2):
    """向量减法：v1 - v2"""
    return [v1[i] - v2[i] for i in range(len(v1))]


def vector_copy(v):
    """复制向量"""
    return v[:]


def matrix_vector_multiply(A, x):
    """矩阵向量乘法：A * x"""
    n = len(A)
    result = [0.0] * n
    for i in range(n):
        result[i] = sum(A[i][j] * x[j] for j in range(n))
    return result


def compute_residual(A, x, b):
    """计算残差：r = b - Ax"""
    Ax = matrix_vector_multiply(A, x)
    return vector_subtract(b, Ax)


def relative_error(x_new, x_old):
    """计算相对误差：||x_new - x_old|| / ||x_new||"""
    diff = vector_subtract(x_new, x_old)
    norm_diff = vector_norm(diff)
    norm_new = vector_norm(x_new)
    if norm_new < 1e-15:  # 避免除零
        return norm_diff
    return norm_diff / norm_new


# ============== 迭代算法 ==============

def gauss_seidel(A, b, x0, max_iter=10000, epsilon=1e-8):
    """
    高斯-塞德尔迭代法求解 Ax = b
    
    参数：
        A: 系数矩阵（n×n列表）
        b: 右端向量（n维列表）
        x0: 初值向量（n维列表）
        max_iter: 最大迭代次数
        epsilon: 误差控制精度
    
    返回：
        (x, k, converged) - 解向量、迭代次数、是否收敛
    """
    n = len(A)
    x = vector_copy(x0)
    
    for k in range(1, max_iter + 1):
        x_old = vector_copy(x)
        
        # 高斯-塞德尔迭代公式
        for i in range(n):
            sigma = 0.0
            for j in range(n):
                if j != i:
                    sigma += A[i][j] * x[j]
            x[i] = (b[i] - sigma) / A[i][i]
        
        # 检查收敛性
        error = relative_error(x, x_old)
        if error < epsilon:
            return x, k, True
        
        # 检查是否发散
        if math.isinf(error) or error > 1e10:
            return x, k, False
    
    return x, max_iter, False


def sor_iteration(A, b, x0, omega, max_iter=10000, epsilon=1e-8):
    """
    SOR（超松弛）迭代法求解 Ax = b
    
    参数：
        A: 系数矩阵（n×n列表）
        b: 右端向量（n维列表）
        x0: 初值向量（n维列表）
        omega: 松弛因子（ω）
        max_iter: 最大迭代次数
        epsilon: 误差控制精度
    
    返回：
        (x, k, converged) - 解向量、迭代次数、是否收敛
    """
    n = len(A)
    x = vector_copy(x0)
    
    for k in range(1, max_iter + 1):
        x_old = vector_copy(x)
        
        # SOR迭代公式
        for i in range(n):
            sigma = 0.0
            for j in range(n):
                if j != i:
                    sigma += A[i][j] * x[j]
            
            # 先计算高斯-塞德尔步
            x_gs = (b[i] - sigma) / A[i][i]
            # 再应用松弛因子
            x[i] = omega * x_gs + (1 - omega) * x_old[i]
        
        # 检查收敛性
        error = relative_error(x, x_old)
        if error < epsilon:
            return x, k, True
        
        # 检查是否发散
        if math.isinf(error) or error > 1e10:
            return x, k, False
    
    return x, max_iter, False


# ============== 测试数据 ==============

# 9×9 矩阵 A
A = [
    [31,  -13,  0,    0,    0,    -10,  0,    0,    0],
    [-13, 35,   -9,   0,    -11,  0,    0,    0,    0],
    [0,   -9,   31,   -10,  0,    0,    0,    0,    0],
    [0,   0,    -10,  79,   -30,  0,    0,    0,    -9],
    [0,   0,    0,    -30,  67,   -7,   0,    0,    0],
    [0,   0,    0,    0,    -7,   47,   -30,  0,    0],
    [0,   0,    0,    0,    0,    -30,  41,   0,    0],
    [0,   0,    0,    0,    -5,   0,    0,    27,   -2],
    [0,   0,    0,    -9,   0,    0,    0,    -2,   29]
]

# 向量 b
b = [-15, 27, -23, 0, -20, 12, -7, 7, 10]


# ============== 主测试函数 ==============

def task1_basic_test():
    """
    任务1：基本测试
    - 初值 x0 = 0
    - 误差控制 ε = 10^(-8)
    - 输出两种迭代方法的结果
    """
    n = len(A)
    x0 = [0.0] * n
    epsilon = 1e-8
    
    # 高斯-塞德尔迭代
    x_gs, k_gs, converged_gs = gauss_seidel(A, b, x0, epsilon=epsilon)
    residual_gs = compute_residual(A, x_gs, b)
    residual_norm_gs = vector_norm(residual_gs)
    
    # SOR迭代（ω = 1.2 作为示例）
    omega = 1.2
    x_sor, k_sor, converged_sor = sor_iteration(A, b, x0, omega, epsilon=epsilon)
    residual_sor = compute_residual(A, x_sor, b)
    residual_norm_sor = vector_norm(residual_sor)
    
    # 保存结果到文件
    with open('task1_results.txt', 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("任务1：基本测试结果\n")
        f.write("="*70 + "\n")
        f.write(f"初值: x0 = [0, 0, ..., 0]\n")
        f.write(f"误差控制: ε = 1e-8\n\n")
        
        f.write("-"*70 + "\n")
        f.write("【高斯-塞德尔迭代法】\n")
        f.write("-"*70 + "\n")
        f.write(f"迭代次数: {k_gs}\n")
        f.write(f"是否收敛: {'是' if converged_gs else '否'}\n")
        f.write(f"残差范数: ||b - Ax*|| = {residual_norm_gs:.6e}\n")
        f.write(f"解向量 x*:\n")
        for i, xi in enumerate(x_gs):
            f.write(f"  x[{i}] = {xi:20.15f}\n")
        f.write("\n")
        
        f.write("-"*70 + "\n")
        f.write(f"【SOR迭代法（ω = {omega}）】\n")
        f.write("-"*70 + "\n")
        f.write(f"迭代次数: {k_sor}\n")
        f.write(f"是否收敛: {'是' if converged_sor else '否'}\n")
        f.write(f"残差范数: ||b - Ax*|| = {residual_norm_sor:.6e}\n")
        f.write(f"解向量 x*:\n")
        for i, xi in enumerate(x_sor):
            f.write(f"  x[{i}] = {xi:20.15f}\n")
    
    return x_gs, k_gs, x_sor, k_sor


def task2_optimal_omega():
    """
    任务2：搜索最佳松弛因子
    - ω = i/50, i = 1, 2, ..., 99
    - 打印迭代步数
    - 找出最佳 ω 值
    """
    n = len(A)
    x0 = [0.0] * n
    epsilon = 1e-8
    
    results = []
    
    for i in range(1, 100):
        omega = i / 50.0
        x, k, converged = sor_iteration(A, b, x0, omega, epsilon=epsilon)
        results.append((omega, k, converged))
    
    # 找出最佳ω（迭代次数最少且收敛的）
    converged_results = [(omega, k) for omega, k, conv in results if conv]
    
    # 保存结果到文件
    with open('task2_results.txt', 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("任务2：最佳松弛因子搜索结果\n")
        f.write("="*70 + "\n")
        f.write(f"测试范围: ω = i/50, i = 1, 2, ..., 99\n\n")
        
        f.write(f"{'ω':>8} {'迭代次数':>12} {'是否收敛':>12}\n")
        f.write("-"*35 + "\n")
        
        for omega, k, converged in results:
            status = "是" if converged else "否"
            f.write(f"{omega:8.4f} {k:12d} {status:>12}\n")
        
        f.write("\n")
        
        if converged_results:
            best_omega, best_k = min(converged_results, key=lambda x: x[1])
            f.write("="*70 + "\n")
            f.write("【最佳松弛因子】\n")
            f.write(f"  ω* = {best_omega:.4f}\n")
            f.write(f"  迭代次数 = {best_k}\n")
            
            # 与高斯-塞德尔比较
            gs_result = [(omega, k) for omega, k, _ in results if abs(omega - 1.0) < 0.01]
            if gs_result:
                gs_k = gs_result[0][1]
                improvement = (gs_k - best_k) / gs_k * 100
                f.write(f"  相比高斯-塞德尔改进: {improvement:.1f}%\n")
            f.write("="*70 + "\n")
            
            return results, best_omega, best_k
        else:
            f.write("警告：所有测试的ω值均未收敛！\n")
            return results, None, None


def save_results_for_plot(results, filename="omega_results.txt"):
    """保存结果到文件，用于后续绘图"""
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("omega,iterations,converged\n")
        for omega, k, converged in results:
            f.write(f"{omega:.4f},{k},{int(converged)}\n")


# ============== 主程序 ==============

if __name__ == "__main__":
    # 执行任务1
    task1_basic_test()
    
    # 执行任务2
    results, best_omega, best_k = task2_optimal_omega()
    
    # 保存结果用于绘图
    if results:
        save_results_for_plot(results)
    
    print("Results saved to task1_results.txt and task2_results.txt")
