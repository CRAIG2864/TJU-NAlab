"""
实验1：多种插值方法的精度和稳定性对比

目标函数：f(x) = c*sin(d*x) + e*cos(f*x)
实验内容：
1. 对比6种插值方法的精度
2. 分析参数变化对精度的影响
3. 测试各方法的稳定性（加扰动）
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


class Experiment1:
    """实验1：插值方法对比"""
    
    def __init__(self, config):
        """
        Args:
            config: 实验配置字典
                - a, b: 插值区间
                - c, d, e, f: 目标函数参数
                - n_sample: 采样点数量（n+1）
                - n_test: 测试点数量（m）
        """
        self.config = config
        self.a = config['a']
        self.b = config['b']
        self.c = config['c']
        self.d = config['d']
        self.e = config['e']
        self.f_param = config['f']
        self.n_sample = config['n_sample']
        self.n_test = config['n_test']
        
        # 创建目标函数
        self.target_func = TargetFunction.trigonometric(
            self.c, self.d, self.e, self.f_param
        )
        
        # 生成采样点
        self.x_sample = Sampler.uniform_sample(self.a, self.b, self.n_sample)
        self.y_sample = [self.target_func(x) for x in self.x_sample]
        
        # 生成测试点
        self.x_test = Sampler.uniform_sample(self.a, self.b, self.n_test)
        self.y_test = [self.target_func(x) for x in self.x_test]
        
        # 插值方法列表
        self.methods = [
            'vandermonde',
            'lagrange',
            'newton',
            'newton_diff',
            'piecewise_linear',
            'piecewise_hermite'
        ]
        
        self.method_names = {
            'vandermonde': 'Vandermonde',
            'lagrange': 'Lagrange',
            'newton': 'Newton',
            'newton_diff': 'Newton Divided Diff',
            'piecewise_linear': 'Piecewise Linear',
            'piecewise_hermite': 'Piecewise Hermite'
        }
    
    def run_accuracy_test(self):
        """运行精度测试"""
        print("=" * 80)
        print("实验1.1: 插值精度对比")
        print("=" * 80)
        print(f"目标函数: f(x) = {self.c}*sin({self.d}*x) + {self.e}*cos({self.f_param}*x)")
        print(f"区间: [{self.a}, {self.b}]")
        print(f"采样点数: {self.n_sample}, 测试点数: {self.n_test}")
        print()
        
        interpolation_results = {}
        error_data = {}
        
        for method in self.methods:
            try:
                # 创建插值对象
                interp = create_interpolation(method, self.x_sample, self.y_sample)
                
                # 进行插值
                y_interp = interp.interpolate_batch(self.x_test)
                interpolation_results[self.method_names[method]] = y_interp
                
                # 计算误差
                metrics = ErrorAnalyzer.compute_all_metrics(self.y_test, y_interp)
                error_data[self.method_names[method]] = metrics
                
                # 打印结果
                print(f"{self.method_names[method]:25s}: MAE={metrics['MAE']:.6e}, "
                      f"RMSE={metrics['RMSE']:.6e}, MaxAE={metrics['MaxAE']:.6e}")
            
            except Exception as ex:
                print(f"{self.method_names[method]:25s}: ERROR - {str(ex)}")
        
        print()
        
        # 生成对比图
        os.makedirs(FIGURES_DIR, exist_ok=True)
        os.makedirs(DATA_DIR, exist_ok=True)
        
        # 生成分组对比图（2个子图：全局方法 vs 分段方法）
        Plotter.plot_interpolation_comparison(
            self.x_sample, self.y_sample,
            self.x_test, self.y_test,
            interpolation_results,
            f'Interpolation Methods Comparison (n={self.n_sample})',
            save_path=os.path.join(FIGURES_DIR, 'exp1_comparison.png')
        )
        
        # 生成网格对比图（每个方法一个子图）
        Plotter.plot_interpolation_comparison_grid(
            self.x_sample, self.y_sample,
            self.x_test, self.y_test,
            interpolation_results,
            f'Interpolation Methods - Individual Views (n={self.n_sample})',
            save_path=os.path.join(FIGURES_DIR, 'exp1_comparison_grid.png')
        )
        
        Plotter.plot_error_comparison(
            error_data,
            f'Error Metrics Comparison (n={self.n_sample})',
            save_path=os.path.join(FIGURES_DIR, 'exp1_errors.png')
        )
        
        # 生成误差表格
        table = Plotter.create_error_table(
            error_data,
            save_path=os.path.join(RESULTS_DIR, 'exp1_error_table.txt')
        )
        print(table)
        print()
        
        # 保存数值数据
        print("保存数值数据...")
        DataExporter.save_interpolation_data(
            self.x_sample, self.y_sample,
            self.x_test, self.y_test,
            interpolation_results,
            save_path=os.path.join(DATA_DIR, 'exp1_interpolation_data.csv')
        )
        
        DataExporter.save_sample_points(
            self.x_sample, self.y_sample,
            save_path=os.path.join(DATA_DIR, 'exp1_sample_points.csv')
        )
        
        DataExporter.save_error_metrics(
            error_data,
            save_path=os.path.join(DATA_DIR, 'exp1_error_metrics.json')
        )
        
        DataExporter.save_experiment_config(
            self.config,
            save_path=os.path.join(DATA_DIR, 'exp1_config.json')
        )
        print()
        
        return error_data
    
    def run_stability_test(self, noise_levels=None):
        """运行稳定性测试（加扰动）"""
        if noise_levels is None:
            noise_levels = [0.001, 0.005, 0.01, 0.05, 0.1]
        
        print("=" * 80)
        print("实验1.2: 插值稳定性测试")
        print("=" * 80)
        print(f"噪声水平: {noise_levels}")
        print()
        
        stability_results = {}
        
        for method in self.methods:
            try:
                method_name = self.method_names[method]
                print(f"测试 {method_name}...")
                
                results = []
                for noise_level in noise_levels:
                    # 添加噪声
                    y_noisy = Sampler.add_noise(self.y_sample, noise_level)
                    
                    # 创建插值对象
                    interp = create_interpolation(method, self.x_sample, y_noisy)
                    
                    # 进行插值
                    y_interp = interp.interpolate_batch(self.x_test)
                    
                    # 计算误差
                    metrics = ErrorAnalyzer.compute_all_metrics(self.y_test, y_interp)
                    metrics['noise_level'] = noise_level
                    
                    results.append(metrics)
                    
                    print(f"  噪声={noise_level:.3f}: MAE={metrics['MAE']:.6e}")
                
                stability_results[method_name] = results
                print()
            
            except Exception as ex:
                print(f"{self.method_names[method]}: ERROR - {str(ex)}\n")
        
        # 绘制稳定性分析图
        Plotter.plot_stability_analysis(
            stability_results,
            'Stability Analysis with Noise',
            save_path=os.path.join(FIGURES_DIR, 'exp1_stability.png')
        )
        
        # 保存稳定性数据
        DataExporter.save_stability_results(
            stability_results,
            save_path=os.path.join(DATA_DIR, 'exp1_stability_results.json')
        )
        
        return stability_results
    
    def run_parameter_variation_test(self):
        """运行参数变化测试"""
        print("=" * 80)
        print("实验1.3: 参数n变化对精度的影响")
        print("=" * 80)
        
        # 测试不同的n值
        n_values = [5, 10, 15, 20, 25, 30]
        errors_by_method = {name: [] for name in self.method_names.values()}
        
        for n in n_values:
            print(f"\n采样点数 n={n}:")
            
            # 生成新的采样点
            x_sample = Sampler.uniform_sample(self.a, self.b, n)
            y_sample = [self.target_func(x) for x in x_sample]
            
            for method in self.methods:
                try:
                    # 创建插值对象
                    interp = create_interpolation(method, x_sample, y_sample)
                    
                    # 进行插值
                    y_interp = interp.interpolate_batch(self.x_test)
                    
                    # 计算误差
                    mae = ErrorAnalyzer.mean_absolute_error(self.y_test, y_interp)
                    errors_by_method[self.method_names[method]].append(mae)
                    
                    print(f"  {self.method_names[method]:25s}: MAE={mae:.6e}")
                
                except Exception as ex:
                    print(f"  {self.method_names[method]:25s}: ERROR - {str(ex)}")
                    errors_by_method[self.method_names[method]].append(float('inf'))
        
        # 绘制参数变化图
        Plotter.plot_multiple_n_comparison(
            n_values,
            errors_by_method,
            'Effect of Sample Size on Interpolation Accuracy',
            save_path=os.path.join(FIGURES_DIR, 'exp1_n_variation.png')
        )
        
        # 保存参数变化数据
        DataExporter.save_n_variation_results(
            n_values,
            errors_by_method,
            save_path=os.path.join(DATA_DIR, 'exp1_n_variation.csv')
        )
        
        return n_values, errors_by_method
    
    def run_all(self):
        """运行所有测试"""
        print("\n" + "=" * 80)
        print(" " * 20 + "实验1：插值方法对比实验")
        print("=" * 80 + "\n")
        
        # 测试1：精度对比
        error_data = self.run_accuracy_test()
        
        # 测试2：稳定性测试
        stability_results = self.run_stability_test()
        
        # 测试3：参数变化测试
        n_values, errors_by_method = self.run_parameter_variation_test()
        
        print("\n" + "=" * 80)
        print("实验1 完成！结果已保存到 results/ 目录")
        print("=" * 80 + "\n")
        
        return {
            'accuracy': error_data,
            'stability': stability_results,
            'n_variation': (n_values, errors_by_method)
        }


def main():
    """主函数"""
    # 默认配置（工程常用配置）
    default_config = {
        'a': 0.0,                      # 区间左端点
        'b': 1.0,                      # 区间右端点（标准化区间[0,1]）
        'c': 1.0,                      # sin项系数
        'd': MathUtils.PI,             # sin项频率（1个周期）
        'e': 0.5,                      # cos项系数（振幅稍小）
        'f': 2.0 * MathUtils.PI,       # cos项频率（2个周期）
        'n_sample': 15,                # 采样点数（工程常用10-20个）
        'n_test': 100                  # 测试点数（足够评估误差）
    }
    
    # 创建实验对象
    exp = Experiment1(default_config)
    
    # 运行所有实验
    results = exp.run_all()
    
    print("\n实验配置:")
    for key, value in default_config.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()

