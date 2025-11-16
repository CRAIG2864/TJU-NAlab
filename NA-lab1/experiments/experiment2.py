"""
实验2：龙格现象分析与插值余项研究

目标函数：f(x) = x^n
实验内容：
1. 观察 m > n+1 的过采样情况
2. 对比拉格朗日和牛顿插值结果
3. 分析插值余项的理论值与实验值
4. 研究龙格函数的插值行为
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
    InterpolationRemainder, create_interpolation, DataExporter
)
from src.visualization import Plotter


class Experiment2:
    """实验2：龙格现象与插值余项分析"""
    
    def __init__(self, config):
        """
        Args:
            config: 实验配置字典
                - a, b: 插值区间
                - n: 多项式次数
                - m: 采样点数量（应满足 m > n+1）
                - n_test: 测试点数量
        """
        self.config = config
        self.a = config['a']
        self.b = config['b']
        self.n = config['n']
        self.m = config['m']
        self.n_test = config['n_test']
        
        # 创建目标函数 f(x) = x^n
        self.target_func = TargetFunction.polynomial(self.n)
        
        # 生成测试点
        self.x_test = Sampler.uniform_sample(self.a, self.b, self.n_test)
        self.y_test = [self.target_func(x) for x in self.x_test]
    
    def test_polynomial_interpolation(self):
        """测试多项式插值（m > n+1的情况）"""
        print("=" * 80)
        print("实验2.1: 多项式插值测试 f(x) = x^n")
        print("=" * 80)
        print(f"多项式次数 n = {self.n}")
        print(f"采样点数 m = {self.m} (> n+1 = {self.n+1})")
        print(f"区间: [{self.a}, {self.b}]")
        print()
        
        # 生成采样点（均匀采样）
        x_sample = Sampler.uniform_sample(self.a, self.b, self.m)
        y_sample = [self.target_func(x) for x in x_sample]
        
        # 测试拉格朗日和牛顿插值
        methods = {
            'Lagrange': 'lagrange',
            'Newton': 'newton'
        }
        
        interpolation_results = {}
        error_data = {}
        
        for name, method in methods.items():
            try:
                print(f"测试 {name} 插值...")
                
                # 创建插值对象
                interp = create_interpolation(method, x_sample, y_sample)
                
                # 进行插值
                y_interp = interp.interpolate_batch(self.x_test)
                interpolation_results[name] = y_interp
                
                # 计算误差
                metrics = ErrorAnalyzer.compute_all_metrics(self.y_test, y_interp)
                error_data[name] = metrics
                
                print(f"  MAE: {metrics['MAE']:.6e}")
                print(f"  RMSE: {metrics['RMSE']:.6e}")
                print(f"  MaxAE: {metrics['MaxAE']:.6e}")
                print()
            
            except Exception as ex:
                print(f"{name}: ERROR - {str(ex)}\n")
        
        # 绘制对比图
        os.makedirs(FIGURES_DIR, exist_ok=True)
        os.makedirs(DATA_DIR, exist_ok=True)
        
        Plotter.plot_interpolation_comparison_single(
            x_sample, y_sample,
            self.x_test, self.y_test,
            interpolation_results,
            f'Polynomial Interpolation: f(x) = x^{self.n} (m={self.m})',
            save_path=os.path.join(FIGURES_DIR, 'exp2_polynomial.png')
        )
        
        # 保存数据
        print("保存数值数据...")
        DataExporter.save_interpolation_data(
            x_sample, y_sample,
            self.x_test, self.y_test,
            interpolation_results,
            save_path=os.path.join(DATA_DIR, 'exp2_polynomial_interpolation.csv')
        )
        
        DataExporter.save_error_metrics(
            error_data,
            save_path=os.path.join(DATA_DIR, 'exp2_polynomial_errors.json')
        )
        
        DataExporter.save_experiment_config(
            self.config,
            save_path=os.path.join(DATA_DIR, 'exp2_config.json')
        )
        print()
        
        return x_sample, y_sample, interpolation_results, error_data
    
    def analyze_interpolation_remainder(self, x_sample, y_sample):
        """分析插值余项"""
        print("=" * 80)
        print("实验2.2: 插值余项分析")
        print("=" * 80)
        
        # 使用拉格朗日插值
        try:
            interp = create_interpolation('lagrange', x_sample, y_sample)
            y_interp = interp.interpolate_batch(self.x_test)
            
            # 计算理论余项上界
            print("计算插值余项理论上界...")
            remainders_theoretical = []
            
            for i, x in enumerate(self.x_test):
                try:
                    bound = InterpolationRemainder.lagrange_remainder_bound(
                        self.target_func, x_sample, x, self.n
                    )
                    remainders_theoretical.append(bound)
                except:
                    remainders_theoretical.append(0.0)
                
                if i % 20 == 0:
                    print(f"  进度: {i}/{len(self.x_test)}")
            
            print("完成！\n")
            
            # 计算实际余项
            remainders_actual = [MathUtils.abs(self.y_test[i] - y_interp[i]) 
                                for i in range(len(self.y_test))]
            
            # 统计分析
            mean_actual = sum(remainders_actual) / len(remainders_actual)
            mean_theoretical = sum(remainders_theoretical) / len(remainders_theoretical)
            max_actual = max(remainders_actual)
            max_theoretical = max(remainders_theoretical)
            
            print("插值余项统计:")
            print(f"  实际余项平均值: {mean_actual:.6e}")
            print(f"  理论余项平均值: {mean_theoretical:.6e}")
            print(f"  实际余项最大值: {max_actual:.6e}")
            print(f"  理论余项最大值: {max_theoretical:.6e}")
            print()
            
            # 绘制余项对比图
            Plotter.plot_remainder_analysis(
                self.x_test, self.y_test, y_interp, remainders_theoretical,
                f'Interpolation Remainder Analysis: f(x) = x^{self.n}',
                save_path=os.path.join(FIGURES_DIR, 'exp2_remainder.png')
            )
            
            return remainders_actual, remainders_theoretical
        
        except Exception as ex:
            print(f"余项分析出错: {str(ex)}\n")
            return None, None
    
    def test_runge_phenomenon(self):
        """测试龙格现象"""
        print("=" * 80)
        print("实验2.3: 龙格现象观察")
        print("=" * 80)
        print("目标函数: f(x) = 1/(1 + 25x^2)")
        print()
        
        # 龙格函数
        runge_func = TargetFunction.runge_function()
        
        # 测试不同的采样点数
        n_values = [5, 10, 15, 20, 25]
        
        for n in n_values:
            print(f"\n采样点数 n = {n}:")
            
            # 均匀采样
            x_uniform = Sampler.uniform_sample(-1, 1, n)
            y_uniform = [runge_func(x) for x in x_uniform]
            
            # 切比雪夫采样
            x_chebyshev = Sampler.chebyshev_sample(-1, 1, n)
            y_chebyshev = [runge_func(x) for x in x_chebyshev]
            
            # 测试点
            x_test = Sampler.uniform_sample(-1, 1, 200)
            y_test = [runge_func(x) for x in x_test]
            
            # 使用拉格朗日插值
            interp_uniform = create_interpolation('lagrange', x_uniform, y_uniform)
            y_interp_uniform = interp_uniform.interpolate_batch(x_test)
            
            interp_cheby = create_interpolation('lagrange', x_chebyshev, y_chebyshev)
            y_interp_cheby = interp_cheby.interpolate_batch(x_test)
            
            # 计算误差
            mae_uniform = ErrorAnalyzer.mean_absolute_error(y_test, y_interp_uniform)
            mae_cheby = ErrorAnalyzer.mean_absolute_error(y_test, y_interp_cheby)
            
            print(f"  均匀采样 MAE: {mae_uniform:.6e}")
            print(f"  切比雪夫采样 MAE: {mae_cheby:.6e}")
            
            # 绘制对比图
            results = {
                'Uniform Sampling': y_interp_uniform,
                'Chebyshev Sampling': y_interp_cheby
            }
            
            Plotter.plot_interpolation_comparison_single(
                x_uniform, y_uniform,
                x_test, y_test,
                results,
                f'Runge Phenomenon: n={n}',
                save_path=os.path.join(FIGURES_DIR, f'exp2_runge_n{n}.png')
            )
        
        print()
    
    def test_different_n_values(self):
        """测试不同n值的影响"""
        print("=" * 80)
        print("实验2.4: 不同多项式次数的插值精度")
        print("=" * 80)
        
        n_values = [2, 3, 4, 5, 6, 7, 8]
        errors_lagrange = []
        errors_newton = []
        
        for n in n_values:
            print(f"\nn = {n}:")
            
            # 创建目标函数 f(x) = x^n
            func = TargetFunction.polynomial(n)
            
            # 采样点数 m = n + 5（过采样）
            m = n + 5
            x_sample = Sampler.uniform_sample(self.a, self.b, m)
            y_sample = [func(x) for x in x_sample]
            
            # 测试点
            x_test = Sampler.uniform_sample(self.a, self.b, 100)
            y_test = [func(x) for x in x_test]
            
            # 拉格朗日插值
            try:
                interp_lag = create_interpolation('lagrange', x_sample, y_sample)
                y_interp_lag = interp_lag.interpolate_batch(x_test)
                mae_lag = ErrorAnalyzer.mean_absolute_error(y_test, y_interp_lag)
                errors_lagrange.append(mae_lag)
                print(f"  Lagrange MAE: {mae_lag:.6e}")
            except:
                errors_lagrange.append(float('inf'))
                print(f"  Lagrange: ERROR")
            
            # 牛顿插值
            try:
                interp_newton = create_interpolation('newton', x_sample, y_sample)
                y_interp_newton = interp_newton.interpolate_batch(x_test)
                mae_newton = ErrorAnalyzer.mean_absolute_error(y_test, y_interp_newton)
                errors_newton.append(mae_newton)
                print(f"  Newton MAE: {mae_newton:.6e}")
            except:
                errors_newton.append(float('inf'))
                print(f"  Newton: ERROR")
        
        # 绘制误差变化图
        errors_by_method = {
            'Lagrange': errors_lagrange,
            'Newton': errors_newton
        }
        
        Plotter.plot_multiple_n_comparison(
            n_values,
            errors_by_method,
            'Interpolation Accuracy vs Polynomial Degree',
            save_path=os.path.join(FIGURES_DIR, 'exp2_n_comparison.png')
        )
        
        print()
    
    def run_all(self):
        """运行所有实验"""
        print("\n" + "=" * 80)
        print(" " * 15 + "实验2：龙格现象与插值余项分析")
        print("=" * 80 + "\n")
        
        # 实验2.1：多项式插值测试
        x_sample, y_sample, interp_results, error_data = self.test_polynomial_interpolation()
        
        # 实验2.2：插值余项分析
        remainders_actual, remainders_theoretical = self.analyze_interpolation_remainder(
            x_sample, y_sample
        )
        
        # 实验2.3：龙格现象观察
        self.test_runge_phenomenon()
        
        # 实验2.4：不同n值的影响
        self.test_different_n_values()
        
        print("\n" + "=" * 80)
        print("实验2 完成！结果已保存到 results/ 目录")
        print("=" * 80 + "\n")
        
        return {
            'interpolation': (interp_results, error_data),
            'remainder': (remainders_actual, remainders_theoretical)
        }


def main():
    """主函数"""
    # 默认配置（工程常用配置）
    default_config = {
        'a': -1.0,                     # 区间左端点（对称区间）
        'b': 1.0,                      # 区间右端点
        'n': 5,                        # 多项式次数（避免过高次）
        'm': 12,                       # 采样点数（m > n+1，满足插值要求）
        'n_test': 100                  # 测试点数
    }
    
    # 创建实验对象
    exp = Experiment2(default_config)
    
    # 运行所有实验
    results = exp.run_all()
    
    print("\n实验配置:")
    for key, value in default_config.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()

