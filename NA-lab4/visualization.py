"""
可视化模块
提供矩阵热力图和残差柱状图
使用专业的科研风格和配色
"""

import matplotlib.pyplot as plt
import matplotlib
from matplotlib import rcParams
import os


def setup_scientific_style():
    """配置科研论文风格"""
    # 设置全局样式
    plt.style.use('seaborn-v0_8-paper')
    
    # 字体配置
    rcParams['font.family'] = 'serif'
    rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    rcParams['font.size'] = 11
    rcParams['axes.labelsize'] = 12
    rcParams['axes.titlesize'] = 14
    rcParams['xtick.labelsize'] = 10
    rcParams['ytick.labelsize'] = 10
    rcParams['legend.fontsize'] = 10
    rcParams['figure.titlesize'] = 16
    
    # 解决负号显示问题
    rcParams['axes.unicode_minus'] = False
    
    # 图形质量
    rcParams['figure.dpi'] = 100
    rcParams['savefig.dpi'] = 300
    rcParams['savefig.bbox'] = 'tight'
    rcParams['savefig.pad_inches'] = 0.1
    
    # 网格样式
    rcParams['grid.alpha'] = 0.3
    rcParams['grid.linestyle'] = '--'
    rcParams['grid.linewidth'] = 0.5
    
    # 轴线样式
    rcParams['axes.linewidth'] = 1.2
    rcParams['axes.edgecolor'] = '#333333'
    
    # 刻度样式
    rcParams['xtick.major.width'] = 1.2
    rcParams['ytick.major.width'] = 1.2
    rcParams['xtick.direction'] = 'in'
    rcParams['ytick.direction'] = 'in'


def plot_matrix_heatmap(matrix, title, filename, figsize=(8, 7)):
    """
    绘制单个矩阵热力图
    
    参数:
        matrix: 输入矩阵
        title: 图表标题
        filename: 保存文件名
        figsize: 图表大小
    """
    setup_scientific_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # 使用科研配色：RdYlBu_r（红-黄-蓝）或 coolwarm
    import numpy as np
    matrix_array = np.array(matrix)
    
    # 使用对称的颜色映射，以0为中心
    vmax = np.abs(matrix_array).max()
    vmin = -vmax
    
    im = ax.imshow(matrix_array, cmap='RdBu_r', aspect='auto', 
                   interpolation='nearest', vmin=vmin, vmax=vmax)
    
    ax.set_title(title, fontweight='bold', pad=20)
    ax.set_xlabel('Column Index', fontweight='bold')
    ax.set_ylabel('Row Index', fontweight='bold')
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Value', rotation=270, labelpad=25, fontweight='bold')
    cbar.ax.tick_params(labelsize=10)
    
    # 添加网格（可选）
    n, m = matrix_array.shape
    if n <= 20 and m <= 20:  # 只在小矩阵上显示网格
        ax.set_xticks(np.arange(m) - 0.5, minor=True)
        ax.set_yticks(np.arange(n) - 0.5, minor=True)
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"[Figure saved: {filename}]")


def plot_multiple_matrices(matrices, titles, filename, figsize=(16, 5)):
    """
    绘制多个矩阵对比图
    
    参数:
        matrices: 矩阵列表
        titles: 标题列表
        filename: 保存文件名
        figsize: 图表大小
    """
    setup_scientific_style()
    import numpy as np
    
    n = len(matrices)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    
    if n == 1:
        axes = [axes]
    
    # 为所有矩阵使用统一的颜色范围
    all_matrices = [np.array(m) for m in matrices]
    vmax = max(np.abs(m).max() for m in all_matrices)
    vmin = -vmax
    
    for idx, (matrix, title) in enumerate(zip(all_matrices, titles)):
        im = axes[idx].imshow(matrix, cmap='RdBu_r', aspect='auto',
                             interpolation='nearest', vmin=vmin, vmax=vmax)
        axes[idx].set_title(title, fontweight='bold', pad=12)
        axes[idx].set_xlabel('Column', fontweight='bold', fontsize=11)
        axes[idx].set_ylabel('Row', fontweight='bold', fontsize=11)
        
        # 添加网格（小矩阵）
        n_rows, n_cols = matrix.shape
        if n_rows <= 20 and n_cols <= 20:
            axes[idx].set_xticks(np.arange(n_cols) - 0.5, minor=True)
            axes[idx].set_yticks(np.arange(n_rows) - 0.5, minor=True)
            axes[idx].grid(which='minor', color='gray', linestyle='-', 
                          linewidth=0.5, alpha=0.2)
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=9)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"[Figure saved: {filename}]")


def plot_residual_bar(residual, method_name, filename, norm_value=None, figsize=(11, 5.5)):
    """
    绘制残差柱状图
    
    参数:
        residual: 残差向量
        method_name: 方法名称
        filename: 保存文件名
        norm_value: 残差范数值
        figsize: 图表大小
    """
    setup_scientific_style()
    import numpy as np
    
    n = len(residual)
    indices = np.arange(n)
    residual_array = np.array(residual)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # 使用专业的配色方案
    colors = ['#d62728' if r > 0 else '#1f77b4' for r in residual]  # 红色(正)/蓝色(负)
    
    bars = ax.bar(indices, residual_array, color=colors, alpha=0.75, 
                  edgecolor='#333333', linewidth=0.8, width=0.85)
    
    # 零线
    ax.axhline(y=0, color='#333333', linestyle='-', linewidth=1.5, zorder=3)
    
    ax.set_xlabel('Component Index', fontsize=12, fontweight='bold')
    ax.set_ylabel('Residual Value', fontsize=12, fontweight='bold')
    
    # 构建标题
    title = f'{method_name}\nResidual Analysis (Ax - b)'
    if norm_value is not None:
        title = f'{method_name}\nResidual Analysis: $||r||_2$ = {norm_value:.6e}'
    ax.set_title(title, fontsize=13, fontweight='bold', pad=20)
    
    # 网格样式
    ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.7)
    ax.set_axisbelow(True)
    
    # 设置刻度
    ax.tick_params(axis='both', which='major', labelsize=10)
    
    # 边框
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        spine.set_edgecolor('#333333')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"[Figure saved: {filename}]")


def plot_comparison_residual(residuals, method_names, filename, figsize=(15, 5.5)):
    """
    绘制多种方法的残差对比
    
    参数:
        residuals: 残差向量列表
        method_names: 方法名称列表
        filename: 保存文件名
        figsize: 图表大小
    """
    setup_scientific_style()
    import numpy as np
    
    n_methods = len(residuals)
    fig, axes = plt.subplots(1, n_methods, figsize=figsize)
    
    if n_methods == 1:
        axes = [axes]
    
    # 为所有子图使用统一的y轴范围
    all_residuals = [np.array(r) for r in residuals]
    ymax = max(np.abs(r).max() for r in all_residuals)
    ylim = [-ymax * 1.1, ymax * 1.1]
    
    for idx, (residual, method_name) in enumerate(zip(all_residuals, method_names)):
        n = len(residual)
        indices = np.arange(n)
        
        colors = ['#d62728' if r > 0 else '#1f77b4' for r in residual]
        axes[idx].bar(indices, residual, color=colors, alpha=0.75, 
                     edgecolor='#333333', linewidth=0.8, width=0.85)
        axes[idx].axhline(y=0, color='#333333', linestyle='-', linewidth=1.5, zorder=3)
        axes[idx].set_xlabel('Component Index', fontsize=11, fontweight='bold')
        axes[idx].set_ylabel('Residual Value', fontsize=11, fontweight='bold')
        axes[idx].set_title(method_name, fontsize=12, fontweight='bold', pad=15)
        axes[idx].grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.7)
        axes[idx].set_axisbelow(True)
        axes[idx].set_ylim(ylim)
        axes[idx].tick_params(axis='both', which='major', labelsize=10)
        
        # 边框样式
        for spine in axes[idx].spines.values():
            spine.set_linewidth(1.2)
            spine.set_edgecolor('#333333')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"[Figure saved: {filename}]")


def ensure_output_dir(directory='output/figures'):
    """确保输出目录存在"""
    if not os.path.exists(directory):
        os.makedirs(directory)

