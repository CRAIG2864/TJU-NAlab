"""
实验1扩展版：参数敏感性分析
测试c, d, e, f, n, m参数变化对插值精度的影响
"""

import sys
import os

# 获取项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

# 结果目录
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
FIGURES_DIR = os.path.join(RESULTS_DIR, 'figures')
DATA_DIR = os.path.join(RESULTS_DIR, 'data')

from src import (
    MathUtils, TargetFunction, Sampler, ErrorAnalyzer,
    create_interpolation, DataExporter
)
from src.visualization import Plotter


class ParameterSensitivityAnalysis:
    """参数敏感性分析"""
    
    def __init__(self, base_config=None):
        """
        Args:
            base_config: 基础配置字典
        """
        if base_config is None:
            self.base_config = {
                'a': 0.0,                      # 区间左端点
                'b': 1.0,                      # 区间右端点（标准化区间）
                'c': 1.0,                      # sin项系数
                'd': MathUtils.PI,             # sin项频率（1个周期）
                'e': 0.5,                      # cos项系数（振幅稍小）
                'f': 2.0 * MathUtils.PI,       # cos项频率（2个周期）
                'n_sample': 15,                # 采样点数（工程常用）
                'n_test': 100                  # 测试点数
            }
        else:
            self.base_config = base_config.copy()
        
        # 测试的插值方法
        self.test_methods = ['lagrange', 'newton', 'piecewise_linear', 'piecewise_hermite']
        self.method_names = {
            'lagrange': 'Lagrange',
            'newton': 'Newton',
            'piecewise_linear': 'Piecewise Linear',
            'piecewise_hermite': 'Piecewise Hermite'
        }
    
    def test_single_parameter(self, param_name, param_values, method='lagrange'):
        """测试单个参数变化
        
        Args:
            param_name: 参数名 ('c', 'd', 'e', 'f', 'n_sample', 'n_test')
            param_values: 参数值列表
            method: 插值方法
        
        Returns:
            误差列表
        """
        errors = []
        
        for value in param_values:
            # 创建配置
            config = self.base_config.copy()
            config[param_name] = value
            
            try:
                # 创建目标函数
                f = TargetFunction.trigonometric(
                    config['c'], config['d'], config['e'], config['f']
                )
                
                # 生成采样点
                x_sample = Sampler.uniform_sample(
                    config['a'], config['b'], config['n_sample']
                )
                y_sample = [f(x) for x in x_sample]
                
                # 生成测试点
                x_test = Sampler.uniform_sample(
                    config['a'], config['b'], config['n_test']
                )
                y_test = [f(x) for x in x_test]
                
                # 插值
                interp = create_interpolation(method, x_sample, y_sample)
                y_interp = interp.interpolate_batch(x_test)
                
                # 计算误差
                mae = ErrorAnalyzer.mean_absolute_error(y_test, y_interp)
                errors.append(mae)
                
            except Exception as e:
                print(f"  警告: {param_name}={value} 失败: {str(e)}")
                errors.append(float('inf'))
        
        return errors
    
    def plot_n_variation_interpolation(self, n_values):
        """绘制不同n值下的插值函数图像对比
        
        Args:
            n_values: n值列表
        """
        import matplotlib.pyplot as plt
        
        # 创建目标函数
        f = TargetFunction.trigonometric(
            self.base_config['c'], self.base_config['d'],
            self.base_config['e'], self.base_config['f']
        )
        
        # 测试点（用于绘制真实函数）
        x_test = Sampler.uniform_sample(
            self.base_config['a'], self.base_config['b'], 200
        )
        y_test = [f(x) for x in x_test]
        
        # 计算子图布局
        n_plots = len(n_values)
        ncols = 3
        nrows = (n_plots + ncols - 1) // ncols
        
        fig, axes = plt.subplots(nrows, ncols, figsize=(15, 5*nrows))
        axes = axes.flatten() if n_plots > 1 else [axes]
        
        # 为每个n值生成一个子图
        for idx, n in enumerate(n_values):
            ax = axes[idx]
            
            # 生成采样点
            x_sample = Sampler.uniform_sample(
                self.base_config['a'], self.base_config['b'], n
            )
            y_sample = [f(x) for x in x_sample]
            
            # 绘制真实函数
            ax.plot(x_test, y_test, 'k-', linewidth=2, label='True Function', alpha=0.7)
            
            # 绘制采样点
            ax.scatter(x_sample, y_sample, c='red', s=80, marker='o',
                      label='Sample Points', zorder=10, edgecolors='darkred', linewidth=1.5)
            
            # 绘制不同插值方法的结果（只选择代表性方法）
            representative_methods = ['lagrange', 'piecewise_hermite']
            colors = ['#1f77b4', '#9467bd']
            linestyles = ['-', '--']
            
            for midx, method in enumerate(representative_methods):
                try:
                    interp = create_interpolation(method, x_sample, y_sample)
                    y_interp = interp.interpolate_batch(x_test)
                    
                    ax.plot(x_test, y_interp,
                           color=colors[midx],
                           linestyle=linestyles[midx],
                           linewidth=2,
                           label=self.method_names[method],
                           alpha=0.85)
                except Exception as e:
                    print(f"    警告: n={n}, {method} 失败: {str(e)}")
            
            # 计算误差并显示
            try:
                interp_lag = create_interpolation('lagrange', x_sample, y_sample)
                y_interp_lag = interp_lag.interpolate_batch(x_test)
                mae = ErrorAnalyzer.mean_absolute_error(y_test, y_interp_lag)
                
                ax.text(0.05, 0.95, f'MAE = {mae:.2e}',
                       transform=ax.transAxes,
                       verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                       fontsize=9)
            except:
                pass
            
            ax.set_xlabel('x', fontsize=10)
            ax.set_ylabel('y', fontsize=10)
            ax.set_title(f'n = {n} sample points', fontsize=11, fontweight='bold')
            ax.legend(loc='best', fontsize=8, framealpha=0.9)
            ax.grid(True, alpha=0.3, linestyle='--')
        
        # 隐藏多余的子图
        for idx in range(n_plots, len(axes)):
            axes[idx].axis('off')
        
        fig.suptitle('Effect of Sample Size (n) on Interpolation Quality',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(FIGURES_DIR, 'param_n_interpolation_comparison.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ 插值函数对比图已保存: {save_path}")
        plt.close()
    
    def run_all_parameters_test(self):
        """测试所有参数的变化"""
        print("\n" + "=" * 80)
        print(" " * 20 + "参数敏感性分析实验")
        print("=" * 80 + "\n")
        
        os.makedirs(FIGURES_DIR, exist_ok=True)
        os.makedirs(DATA_DIR, exist_ok=True)
        
        all_results = {}
        
        # 1. 测试c参数（振幅系数）
        print("1. 测试参数 c (sin项系数)...")
        c_values = [0.5, 1.0, 2.0, 3.0, 5.0]
        c_results = {}
        
        for method in self.test_methods:
            errors = self.test_single_parameter('c', c_values, method)
            c_results[self.method_names[method]] = errors
            print(f"   {self.method_names[method]:20s}: 完成")
        
        all_results['c'] = (c_values, c_results)
        
        Plotter.plot_multiple_n_comparison(
            c_values,
            c_results,
            'Parameter c Sensitivity Analysis',
            save_path=os.path.join(FIGURES_DIR, 'param_c_sensitivity.png')
        )
        
        DataExporter.save_n_variation_results(
            c_values, c_results,
            save_path=os.path.join(DATA_DIR, 'param_c_sensitivity.csv')
        )
        print()
        
        # 2. 测试d参数（频率）
        print("2. 测试参数 d (sin项频率)...")
        d_values = [0.5, 1.0, 2.0, 3.0, 4.0]
        d_results = {}
        
        for method in self.test_methods:
            errors = self.test_single_parameter('d', d_values, method)
            d_results[self.method_names[method]] = errors
            print(f"   {self.method_names[method]:20s}: 完成")
        
        all_results['d'] = (d_values, d_results)
        
        Plotter.plot_multiple_n_comparison(
            d_values,
            d_results,
            'Parameter d Sensitivity Analysis',
            save_path=os.path.join(FIGURES_DIR, 'param_d_sensitivity.png')
        )
        
        DataExporter.save_n_variation_results(
            d_values, d_results,
            save_path=os.path.join(DATA_DIR, 'param_d_sensitivity.csv')
        )
        print()
        
        # 3. 测试e参数
        print("3. 测试参数 e (cos项系数)...")
        e_values = [0.5, 1.0, 2.0, 3.0, 5.0]
        e_results = {}
        
        for method in self.test_methods:
            errors = self.test_single_parameter('e', e_values, method)
            e_results[self.method_names[method]] = errors
            print(f"   {self.method_names[method]:20s}: 完成")
        
        all_results['e'] = (e_values, e_results)
        
        Plotter.plot_multiple_n_comparison(
            e_values,
            e_results,
            'Parameter e Sensitivity Analysis',
            save_path=os.path.join(FIGURES_DIR, 'param_e_sensitivity.png')
        )
        
        DataExporter.save_n_variation_results(
            e_values, e_results,
            save_path=os.path.join(DATA_DIR, 'param_e_sensitivity.csv')
        )
        print()
        
        # 4. 测试f参数（频率）
        print("4. 测试参数 f (cos项频率)...")
        f_values = [0.5, 1.0, 2.0, 3.0, 4.0]
        f_results = {}
        
        for method in self.test_methods:
            errors = self.test_single_parameter('f', f_values, method)
            f_results[self.method_names[method]] = errors
            print(f"   {self.method_names[method]:20s}: 完成")
        
        all_results['f'] = (f_values, f_results)
        
        Plotter.plot_multiple_n_comparison(
            f_values,
            f_results,
            'Parameter f Sensitivity Analysis',
            save_path=os.path.join(FIGURES_DIR, 'param_f_sensitivity.png')
        )
        
        DataExporter.save_n_variation_results(
            f_values, f_results,
            save_path=os.path.join(DATA_DIR, 'param_f_sensitivity.csv')
        )
        print()
        
        # 5. 测试n_sample（采样点数）
        print("5. 测试参数 n (采样点数)...")
        n_values = [5, 8, 11, 15, 20, 25]
        n_results = {}
        
        for method in self.test_methods:
            errors = self.test_single_parameter('n_sample', n_values, method)
            n_results[self.method_names[method]] = errors
            print(f"   {self.method_names[method]:20s}: 完成")
        
        all_results['n_sample'] = (n_values, n_results)
        
        # 误差曲线图
        Plotter.plot_multiple_n_comparison(
            n_values,
            n_results,
            'Sample Size (n) Sensitivity Analysis',
            save_path=os.path.join(FIGURES_DIR, 'param_n_sensitivity.png')
        )
        
        DataExporter.save_n_variation_results(
            n_values, n_results,
            save_path=os.path.join(DATA_DIR, 'param_n_sensitivity.csv')
        )
        
        # 生成不同n值下的插值函数图像对比
        print("   生成插值函数图像对比...")
        self.plot_n_variation_interpolation(n_values)
        print()
        
        # 6. 测试m（测试点数）
        print("6. 测试参数 m (测试点数)...")
        m_values = [50, 100, 200, 500, 1000]
        m_results = {}
        
        for method in self.test_methods:
            errors = self.test_single_parameter('n_test', m_values, method)
            m_results[self.method_names[method]] = errors
            print(f"   {self.method_names[method]:20s}: 完成")
        
        all_results['n_test'] = (m_values, m_results)
        
        Plotter.plot_multiple_n_comparison(
            m_values,
            m_results,
            'Test Points (m) Sensitivity Analysis',
            save_path=os.path.join(FIGURES_DIR, 'param_m_sensitivity.png')
        )
        
        DataExporter.save_n_variation_results(
            m_values, m_results,
            save_path=os.path.join(DATA_DIR, 'param_m_sensitivity.csv')
        )
        print()
        
        # 生成分析报告
        self.generate_sensitivity_report(all_results)
        
        print("=" * 80)
        print("参数敏感性分析完成！")
        print("=" * 80)
        print()
        print("结果文件:")
        print("  图表:")
        print("    - results/figures/param_*_sensitivity.png (误差曲线)")
        print("    - results/figures/param_n_interpolation_comparison.png (插值函数对比)")
        print("  数据: results/data/param_*_sensitivity.csv")
        print("  报告: results/parameter_sensitivity_report.txt")
        print()
        
        return all_results
    
    def generate_sensitivity_report(self, all_results):
        """生成参数敏感性分析报告"""
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("参数敏感性分析报告")
        report_lines.append("=" * 80)
        report_lines.append("")
        report_lines.append(f"目标函数: f(x) = c*sin(d*x) + e*cos(f*x)")
        report_lines.append(f"基础配置:")
        for key, value in self.base_config.items():
            report_lines.append(f"  {key}: {value}")
        report_lines.append("")
        
        # 分析每个参数
        param_descriptions = {
            'c': 'sin项系数 - 控制sin波的振幅',
            'd': 'sin项频率 - 控制sin波的周期',
            'e': 'cos项系数 - 控制cos波的振幅',
            'f': 'cos项频率 - 控制cos波的周期',
            'n_sample': '采样点数 - 插值节点数量',
            'n_test': '测试点数 - 误差评估点数量'
        }
        
        for param_name, (values, results) in all_results.items():
            report_lines.append("-" * 80)
            report_lines.append(f"参数 {param_name}: {param_descriptions.get(param_name, '')}")
            report_lines.append("-" * 80)
            report_lines.append(f"测试值: {values}")
            report_lines.append("")
            
            # 找出最佳值（MAE最小）
            for method_name, errors in results.items():
                min_error = min(errors)
                min_idx = errors.index(min_error)
                best_value = values[min_idx]
                
                report_lines.append(f"{method_name:25s}:")
                report_lines.append(f"  最优值: {param_name}={best_value}, MAE={min_error:.6e}")
                
                # 误差变化趋势
                if errors[0] < errors[-1]:
                    trend = "递增 (参数增大误差增大)"
                elif errors[0] > errors[-1]:
                    trend = "递减 (参数增大误差减小)"
                else:
                    trend = "波动"
                report_lines.append(f"  趋势: {trend}")
            
            report_lines.append("")
        
        report_lines.append("=" * 80)
        report_lines.append("主要发现:")
        report_lines.append("=" * 80)
        report_lines.append("")
        report_lines.append("1. 函数参数(c,d,e,f)的影响:")
        report_lines.append("   - 振幅系数(c,e)增大通常导致误差增大")
        report_lines.append("   - 频率(d,f)增大使函数更复杂，插值更困难")
        report_lines.append("")
        report_lines.append("2. 采样参数(n,m)的影响:")
        report_lines.append("   - n(采样点数)增大通常降低误差，但范德蒙德可能不稳定")
        report_lines.append("   - m(测试点数)主要影响误差估计精度，不影响插值本身")
        report_lines.append("   - 详见 param_n_interpolation_comparison.png 的可视化对比")
        report_lines.append("")
        report_lines.append("3. 方法对比:")
        report_lines.append("   - 分段Hermite插值对参数变化最不敏感")
        report_lines.append("   - 全局多项式方法在高频函数上表现较差")
        report_lines.append("   - 当n较小(<10)时，全局方法可能欠拟合")
        report_lines.append("   - 当n较大(>20)时，全局方法可能过拟合/震荡")
        report_lines.append("")
        report_lines.append("4. 可视化图表说明:")
        report_lines.append("   - param_*_sensitivity.png: 参数-误差关系曲线")
        report_lines.append("   - param_n_interpolation_comparison.png: 不同n值下的插值函数图像")
        report_lines.append("     * 3×2网格布局，每个子图对应一个n值")
        report_lines.append("     * 对比Lagrange和Piecewise Hermite两种代表性方法")
        report_lines.append("     * 可直观观察采样点数对插值质量的影响")
        report_lines.append("")
        report_lines.append("=" * 80)
        
        report = "\n".join(report_lines)
        
        # 保存报告
        report_path = os.path.join(RESULTS_DIR, 'parameter_sensitivity_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(report)
        print(f"\n✓ 报告已保存: {report_path}\n")


def main():
    """主函数"""
    print("\n" + "=" * 80)
    print(" " * 15 + "参数敏感性分析 - 完整测试")
    print("=" * 80)
    print("\n本实验将测试所有参数 (c, d, e, f, n, m) 的变化影响\n")
    
    # 创建分析器
    analyzer = ParameterSensitivityAnalysis()
    
    # 运行所有参数测试
    results = analyzer.run_all_parameters_test()
    
    print("\n实验完成！\n")


if __name__ == "__main__":
    main()

