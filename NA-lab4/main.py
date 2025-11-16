"""
主程序 - 线性方程组求解测试
"""

import time
from utils import *
from gaussian_elimination import gaussian_elimination_with_pivoting
from lu_decomposition import lu_decomposition, solve_with_lu
from visualization import *


def verify_solution(A, x, b):
    """
    验证解的正确性
    
    参数:
        A: 系数矩阵
        x: 解向量
        b: 右端向量
    
    返回:
        residual: 残差向量 Ax - b
        norm: 残差范数
    """
    Ax = matrix_multiply(A, x)
    residual = vector_subtract(Ax, b)
    norm = vector_norm(residual)
    return residual, norm


def test_gaussian_elimination():
    """测试1：列主元高斯消元法"""
    print("\n" + "=" * 60)
    print("测试1：列主元高斯消元法")
    print("=" * 60)
    
    # 给定的9×9稀疏矩阵
    A = [
        [31, -13, 0, 0, 0, -10, 0, 0, 0],
        [-13, 35, -9, 0, -11, 0, 0, 0, 0],
        [0, -9, 31, -10, 0, 0, 0, 0, 0],
        [0, 0, -10, 79, -30, 0, 0, 0, -9],
        [0, 0, 0, -30, 57, -7, 0, -5, 0],
        [0, 0, 0, 0, -7, 47, -30, 0, 0],
        [0, 0, 0, 0, 0, -30, 41, 0, 0],
        [0, 0, 0, 0, -5, 0, 0, 27, -2],
        [0, 0, 0, -9, 0, 0, 0, -2, 29]
    ]
    
    b = [-15, 27, -23, 0, -20, 12, -7, 7, 10]
    
    print_matrix(A, "输入矩阵 A (9×9)")
    print_vector(b, "输入向量 b")
    
    # 求解
    start_time = time.time()
    x, augmented = gaussian_elimination_with_pivoting(A, b)
    elapsed_time = time.time() - start_time
    
    print_augmented_matrix(augmented, "消元后的增广矩阵 [A|b]")
    print_vector(x, "解向量 x")
    
    # 验证解
    residual, norm = verify_solution(A, x, b)
    print(f"残差范数 ||Ax - b||₂ = {norm:.6e}")
    
    if norm < 1e-8:
        print("✓ 解的精度: 优秀")
    elif norm < 1e-6:
        print("✓ 解的精度: 良好")
    else:
        print("⚠ 解的精度: 可接受")
    
    print(f"\n计算时间: {elapsed_time:.6f} 秒")
    
    # 可视化
    ensure_output_dir()
    
    # 提取消元后的系数矩阵（不含b列）
    n = len(augmented)
    augmented_A = [[augmented[i][j] for j in range(n)] for i in range(n)]
    
    plot_multiple_matrices(
        [A, augmented_A],
        ['Original Matrix A', 'After Elimination'],
        'output/figures/test1_matrices.png',
        figsize=(14, 5)
    )
    
    plot_residual_bar(
        residual,
        'Gaussian Elimination with Partial Pivoting',
        'output/figures/test1_residual.png',
        norm_value=norm
    )
    
    return x, norm


def test_lu_decomposition():
    """测试2：LU分解法"""
    print("\n" + "=" * 60)
    print("测试2：LU分解法")
    print("=" * 60)
    
    # 给定的9×9密集矩阵
    A = [
        [30, 33, -43, -11, -38, -29, 37, 28, 23],
        [-480, -523, 644, 128, 621, 480, -618, -489, -329],
        [60, 266, -1862, -1991, 464, 546, -968, -1567, 1652],
        [540, 624, -782, 290, -893, 123, 567, 5, -122],
        [-450, -675, 2245, 2326, -1512, 1230, -822, 129, -189],
        [-300, -120, -1114, -1295, 1946, 302, -376, -1540, -609],
        [1080, 998, 508, 2460, -1628, -1358, 2896, 2828, -2002],
        [-1080, -1408, 3340, 2267, 21, -1202, 866, -2690, -1351],
        [-300, -435, 1594, 1685, 340, 2279, -27, 2917, -2336]
    ]
    
    b = [188, -3145, -4994, 680, 7845, 1876, 9712, -11599, 10127]
    
    print_matrix(A, "输入矩阵 A (9×9)")
    print_vector(b, "输入向量 b")
    
    # LU分解
    start_time = time.time()
    L, U = lu_decomposition(A)
    x = solve_with_lu(L, U, b)
    elapsed_time = time.time() - start_time
    
    print_matrix(L, "下三角矩阵 L (对角线为1)")
    print_matrix(U, "上三角矩阵 U")
    print_vector(x, "解向量 x")
    
    # 验证解
    residual, norm = verify_solution(A, x, b)
    print(f"残差范数 ||Ax - b||₂ = {norm:.6e}")
    
    if norm < 1e-8:
        print("✓ 解的精度: 优秀")
    elif norm < 1e-6:
        print("✓ 解的精度: 良好")
    else:
        print("⚠ 解的精度: 可接受")
    
    print(f"\n计算时间: {elapsed_time:.6f} 秒")
    
    # 可视化
    ensure_output_dir()
    
    plot_multiple_matrices(
        [A, L, U],
        ['Original Matrix A', 'Lower Triangular L', 'Upper Triangular U'],
        'output/figures/test2_lu_matrices.png',
        figsize=(17, 5)
    )
    
    plot_residual_bar(
        residual,
        'LU Decomposition Method',
        'output/figures/test2_residual.png',
        norm_value=norm
    )
    
    return x, norm


def test_random_matrix(n=20):
    """测试3：随机矩阵测试（两种方法对比）"""
    print("\n" + "=" * 60)
    print(f"测试3：随机生成 {n}×{n} 矩阵（两种方法对比）")
    print("=" * 60)
    
    # 生成随机矩阵和向量
    A = generate_random_matrix(n, -100, 100)
    b = generate_random_vector(n, -100, 100)
    
    print(f"已生成随机 {n}×{n} 矩阵 A 和向量 b")
    print(f"矩阵元素范围: [-100, 100]")
    
    # 方法1：列主元高斯消元法
    print("\n--- 方法1：列主元高斯消元法 ---")
    start_time = time.time()
    try:
        x1, _ = gaussian_elimination_with_pivoting(A, b)
        time1 = time.time() - start_time
        residual1, norm1 = verify_solution(A, x1, b)
        print(f"残差范数: {norm1:.6e}")
        print(f"计算时间: {time1:.6f} 秒")
        method1_success = True
    except Exception as e:
        print(f"✗ 求解失败: {e}")
        method1_success = False
    
    # 方法2：LU分解法
    print("\n--- 方法2：LU分解法 ---")
    start_time = time.time()
    try:
        L, U = lu_decomposition(A)
        x2 = solve_with_lu(L, U, b)
        time2 = time.time() - start_time
        residual2, norm2 = verify_solution(A, x2, b)
        print(f"残差范数: {norm2:.6e}")
        print(f"计算时间: {time2:.6f} 秒")
        method2_success = True
    except Exception as e:
        print(f"✗ 求解失败: {e}")
        method2_success = False
    
    # 对比分析
    if method1_success and method2_success:
        print("\n--- 两种方法对比 ---")
        
        # 解的差异
        diff = vector_subtract(x1, x2)
        diff_norm = vector_norm(diff)
        print(f"解向量差异 ||x1 - x2||₂ = {diff_norm:.6e}")
        
        if diff_norm < 1e-8:
            print("✓ 两种方法的解高度一致")
        elif diff_norm < 1e-6:
            print("✓ 两种方法的解基本一致")
        else:
            print("⚠ 两种方法的解存在一定差异")
        
        # 可视化
        ensure_output_dir()
        
        # 矩阵热力图
        plot_matrix_heatmap(
            A,
            f'Random Matrix A ({n}×{n})',
            'output/figures/test3_matrix.png',
            figsize=(10, 9)
        )
        
        # 残差对比
        plot_comparison_residual(
            [residual1, residual2],
            [f'Gaussian Elimination\n$||r||_2$ = {norm1:.2e}', 
             f'LU Decomposition\n$||r||_2$ = {norm2:.2e}'],
            'output/figures/test3_residuals.png',
            figsize=(15, 5.5)
        )
        
        # 打印部分解向量（如果维度较大）
        if n <= 10:
            print_vector(x1, "解向量 x (列主元法)")
        else:
            print(f"\n解向量 x 的前5个分量:")
            for i in range(min(5, n)):
                print(f"  x[{i}] = {x1[i]:.6f}")
            print("  ...")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print(" " * 15 + "线性方程组求解实验")
    print(" " * 10 + "Numerical Analysis Lab 4")
    print("=" * 60)
    
    # 确保输出目录存在
    ensure_output_dir()
    
    try:
        # 测试1：列主元高斯消元法
        test_gaussian_elimination()
        
        # 测试2：LU分解法
        test_lu_decomposition()
        
        # 测试3：随机矩阵测试
        test_random_matrix(n=20)
        
        print("\n" + "=" * 60)
        print("所有测试完成！")
        print("结果已保存到 output/figures/ 目录")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ 程序执行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

