"""
可视化模块
使用matplotlib生成实验结果图表
"""

import matplotlib
# 在无GUI环境中使用非交互式后端
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .math_utils import MathUtils

# 设置中文字体支持
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


class Plotter:
    """绘图器类"""
    
    @staticmethod
    def plot_interpolation_comparison(x_sample, y_sample, x_test, y_test, 
                                     interpolation_results, title, save_path=None):
        """绘制插值方法对比图（分组子图版本）
        
        Args:
            x_sample: 采样点x坐标
            y_sample: 采样点y坐标
            x_test: 测试点x坐标
            y_test: 真实函数值
            interpolation_results: 字典 {方法名: 插值结果}
            title: 图表标题
            save_path: 保存路径（可选）
        """
        # 分组：全局多项式方法 vs 分段方法
        global_methods = {}
        piecewise_methods = {}
        
        for method_name, y_interp in interpolation_results.items():
            if 'Piecewise' in method_name or 'Linear' in method_name:
                piecewise_methods[method_name] = y_interp
            else:
                global_methods[method_name] = y_interp
        
        # 创建2个子图（上下布局）
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # 子图1：全局多项式方法
        ax1 = axes[0]
        ax1.plot(x_test, y_test, 'k-', linewidth=2.5, label='True Function', alpha=0.8, zorder=1)
        ax1.scatter(x_sample, y_sample, c='red', s=80, marker='o', 
                   label='Sample Points', zorder=10, edgecolors='darkred', linewidth=1.5)
        
        colors1 = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        linestyles1 = ['-', '--', '-.', ':']
        
        for idx, (method_name, y_interp) in enumerate(global_methods.items()):
            ax1.plot(x_test, y_interp, 
                    color=colors1[idx % len(colors1)],
                    linestyle=linestyles1[idx % len(linestyles1)],
                    linewidth=2,
                    label=method_name,
                    alpha=0.85)
        
        ax1.set_xlabel('x', fontsize=11)
        ax1.set_ylabel('y', fontsize=11)
        ax1.set_title('Global Polynomial Interpolation Methods', fontsize=12, fontweight='bold')
        ax1.legend(loc='best', fontsize=9, framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        # 子图2：分段插值方法
        ax2 = axes[1]
        ax2.plot(x_test, y_test, 'k-', linewidth=2.5, label='True Function', alpha=0.8, zorder=1)
        ax2.scatter(x_sample, y_sample, c='red', s=80, marker='o', 
                   label='Sample Points', zorder=10, edgecolors='darkred', linewidth=1.5)
        
        colors2 = ['#9467bd', '#8c564b', '#e377c2']
        linestyles2 = ['-', '--', '-.']
        
        for idx, (method_name, y_interp) in enumerate(piecewise_methods.items()):
            ax2.plot(x_test, y_interp, 
                    color=colors2[idx % len(colors2)],
                    linestyle=linestyles2[idx % len(linestyles2)],
                    linewidth=2,
                    label=method_name,
                    alpha=0.85)
        
        ax2.set_xlabel('x', fontsize=11)
        ax2.set_ylabel('y', fontsize=11)
        ax2.set_title('Piecewise Interpolation Methods', fontsize=12, fontweight='bold')
        ax2.legend(loc='best', fontsize=9, framealpha=0.9)
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        # 总标题
        fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ 图表已保存: {save_path}")
        
        # plt.show()  # 在无GUI环境中不显示
        plt.close()
    
    @staticmethod
    def plot_interpolation_comparison_single(x_sample, y_sample, x_test, y_test, 
                                            interpolation_results, title, save_path=None):
        """绘制插值方法对比图（单图版本 - 用于exp2）
        
        Args:
            x_sample: 采样点x坐标
            y_sample: 采样点y坐标
            x_test: 测试点x坐标
            y_test: 真实函数值
            interpolation_results: 字典 {方法名: 插值结果}
            title: 图表标题
            save_path: 保存路径（可选）
        """
        plt.figure(figsize=(12, 8))
        
        # 绘制真实函数
        plt.plot(x_test, y_test, 'k-', linewidth=2, label='True Function', alpha=0.7)
        
        # 绘制采样点
        plt.scatter(x_sample, y_sample, c='red', s=100, marker='o', 
                   label='Sample Points', zorder=5)
        
        # 绘制各插值方法的结果
        colors = plt.cm.tab10.colors
        linestyles = ['-', '--', '-.', ':', '-', '--']
        
        for idx, (method_name, y_interp) in enumerate(interpolation_results.items()):
            plt.plot(x_test, y_interp, 
                    color=colors[idx % len(colors)],
                    linestyle=linestyles[idx % len(linestyles)],
                    linewidth=1.5,
                    label=method_name,
                    alpha=0.8)
        
        plt.xlabel('x', fontsize=12)
        plt.ylabel('y', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc='best', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ 图表已保存: {save_path}")
        
        # plt.show()  # 在无GUI环境中不显示
        plt.close()
    
    @staticmethod
    def plot_interpolation_comparison_grid(x_sample, y_sample, x_test, y_test, 
                                          interpolation_results, title, save_path=None):
        """绘制插值方法对比图（网格子图版本 - 每个方法一个子图）
        
        Args:
            x_sample: 采样点x坐标
            y_sample: 采样点y坐标
            x_test: 测试点x坐标
            y_test: 真实函数值
            interpolation_results: 字典 {方法名: 插值结果}
            title: 图表标题
            save_path: 保存路径（可选）
        """
        n_methods = len(interpolation_results)
        
        # 计算子图布局 (尽量接近正方形)
        ncols = 3
        nrows = (n_methods + ncols - 1) // ncols
        
        fig, axes = plt.subplots(nrows, ncols, figsize=(15, 5*nrows))
        axes = axes.flatten() if n_methods > 1 else [axes]
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        
        for idx, (method_name, y_interp) in enumerate(interpolation_results.items()):
            ax = axes[idx]
            
            # 绘制真实函数
            ax.plot(x_test, y_test, 'k-', linewidth=2, label='True', alpha=0.7)
            
            # 绘制插值结果
            ax.plot(x_test, y_interp, 
                   color=colors[idx % len(colors)],
                   linewidth=2,
                   label=method_name,
                   alpha=0.85)
            
            # 绘制采样点
            ax.scatter(x_sample, y_sample, c='red', s=60, marker='o', 
                      label='Samples', zorder=5, edgecolors='darkred')
            
            ax.set_xlabel('x', fontsize=10)
            ax.set_ylabel('y', fontsize=10)
            ax.set_title(method_name, fontsize=11, fontweight='bold')
            ax.legend(loc='best', fontsize=9)
            ax.grid(True, alpha=0.3)
        
        # 隐藏多余的子图
        for idx in range(n_methods, len(axes)):
            axes[idx].axis('off')
        
        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ 图表已保存: {save_path}")
        
        # plt.show()  # 在无GUI环境中不显示
        plt.close()
    
    @staticmethod
    def plot_error_comparison(error_data, title, save_path=None):
        """绘制误差对比柱状图
        
        Args:
            error_data: 字典 {方法名: 误差指标字典}
            title: 图表标题
            save_path: 保存路径（可选）
        """
        methods = list(error_data.keys())
        metrics = ['MAE', 'RMSE', 'MaxAE']
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for idx, metric in enumerate(metrics):
            values = [error_data[method][metric] for method in methods]
            
            axes[idx].bar(range(len(methods)), values, color=plt.cm.Set3.colors)
            axes[idx].set_xlabel('Method', fontsize=11)
            axes[idx].set_ylabel(metric, fontsize=11)
            axes[idx].set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
            axes[idx].set_xticks(range(len(methods)))
            axes[idx].set_xticklabels(methods, rotation=45, ha='right', fontsize=9)
            axes[idx].grid(True, axis='y', alpha=0.3)
            
            # 在柱子上显示数值
            for i, v in enumerate(values):
                axes[idx].text(i, v, f'{v:.2e}', ha='center', va='bottom', fontsize=8)
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ 图表已保存: {save_path}")
        
        # plt.show()  # 在无GUI环境中不显示
        plt.close()
    
    @staticmethod
    def plot_stability_analysis(stability_results, title, save_path=None):
        """绘制稳定性分析图
        
        Args:
            stability_results: 字典 {方法名: [{noise_level: x, MAE: y, ...}, ...]}
            title: 图表标题
            save_path: 保存路径（可选）
        """
        plt.figure(figsize=(12, 7))
        
        colors = plt.cm.Set2.colors
        markers = ['o', 's', '^', 'D', 'v', 'p']
        
        for idx, (method_name, results) in enumerate(stability_results.items()):
            noise_levels = [r['noise_level'] for r in results]
            maes = [r['MAE'] for r in results]
            
            plt.plot(noise_levels, maes, 
                    color=colors[idx % len(colors)],
                    marker=markers[idx % len(markers)],
                    markersize=8,
                    linewidth=2,
                    label=method_name)
        
        plt.xlabel('Noise Level', fontsize=12)
        plt.ylabel('Mean Absolute Error', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc='best', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ 图表已保存: {save_path}")
        
        # plt.show()  # 在无GUI环境中不显示
        plt.close()
    
    @staticmethod
    def plot_remainder_analysis(x_test, y_true, y_interp, remainders_theoretical,
                               title, save_path=None):
        """绘制插值余项分析图
        
        Args:
            x_test: 测试点x坐标
            y_true: 真实函数值
            y_interp: 插值结果
            remainders_theoretical: 理论余项上界
            title: 图表标题
            save_path: 保存路径（可选）
        """
        # 计算实际余项
        remainders_actual = [MathUtils.abs(y_true[i] - y_interp[i]) 
                            for i in range(len(y_true))]
        
        plt.figure(figsize=(12, 6))
        
        plt.plot(x_test, remainders_actual, 'b-', linewidth=2, 
                label='Actual Remainder', alpha=0.7)
        plt.plot(x_test, remainders_theoretical, 'r--', linewidth=2, 
                label='Theoretical Bound', alpha=0.7)
        
        plt.xlabel('x', fontsize=12)
        plt.ylabel('Remainder |f(x) - P(x)|', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc='best', fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ 图表已保存: {save_path}")
        
        # plt.show()  # 在无GUI环境中不显示
        plt.close()
    
    @staticmethod
    def plot_multiple_n_comparison(n_values, errors_by_method, title, save_path=None):
        """绘制不同n值下的误差对比
        
        Args:
            n_values: n值列表
            errors_by_method: 字典 {方法名: [error1, error2, ...]}
            title: 图表标题
            save_path: 保存路径（可选）
        """
        plt.figure(figsize=(12, 7))
        
        colors = plt.cm.tab10.colors
        markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'h']
        
        for idx, (method_name, errors) in enumerate(errors_by_method.items()):
            plt.plot(n_values, errors,
                    color=colors[idx % len(colors)],
                    marker=markers[idx % len(markers)],
                    markersize=8,
                    linewidth=2,
                    label=method_name)
        
        plt.xlabel('Number of Sample Points (n+1)', fontsize=12)
        plt.ylabel('Mean Absolute Error', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc='best', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ 图表已保存: {save_path}")
        
        # plt.show()  # 在无GUI环境中不显示
        plt.close()
    
    @staticmethod
    def create_error_table(error_data, save_path=None):
        """创建误差对比表格
        
        Args:
            error_data: 字典 {方法名: 误差指标字典}
            save_path: 保存路径（可选，.txt文件）
        
        Returns:
            格式化的表格字符串
        """
        # 表头
        header = f"{'Method':<25} {'MAE':>12} {'MSE':>12} {'RMSE':>12} {'MaxAE':>12} {'MRE':>12}"
        separator = "=" * len(header)
        
        lines = [separator, header, separator]
        
        # 数据行
        for method_name, metrics in error_data.items():
            line = f"{method_name:<25} "
            line += f"{metrics['MAE']:>12.4e} "
            line += f"{metrics['MSE']:>12.4e} "
            line += f"{metrics['RMSE']:>12.4e} "
            line += f"{metrics['MaxAE']:>12.4e} "
            line += f"{metrics['MRE']:>12.4e}"
            lines.append(line)
        
        lines.append(separator)
        
        table = "\n".join(lines)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(table)
            print(f"  ✓ 表格已保存: {save_path}")
        
        return table


# 测试代码
if __name__ == "__main__":
    import sys
    sys.path.append('..')
    from src.utils import Sampler, TargetFunction
    
    # 生成测试数据
    f = TargetFunction.trigonometric(1, 2, 1, 1)
    x_sample = Sampler.uniform_sample(0, MathUtils.PI, 6)
    y_sample = [f(x) for x in x_sample]
    x_test = Sampler.uniform_sample(0, MathUtils.PI, 100)
    y_test = [f(x) for x in x_test]
    
    # 测试绘图
    results = {
        'Method1': [f(x) * 0.95 for x in x_test],
        'Method2': [f(x) * 1.05 for x in x_test],
    }
    
    Plotter.plot_interpolation_comparison(
        x_sample, y_sample, x_test, y_test, results,
        'Test Interpolation Comparison'
    )

