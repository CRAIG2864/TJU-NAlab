"""
工具函数模块
包含采样、误差计算、稳定性测试等辅助功能
"""

import random
from .math_utils import MathUtils


class TargetFunction:
    """目标函数类"""
    
    @staticmethod
    def trigonometric(c, d, e, f):
        """创建三角函数 f(x) = c*sin(d*x) + e*cos(f*x)
        
        Args:
            c, d, e, f: 函数参数
        
        Returns:
            函数对象
        """
        def func(x):
            return c * MathUtils.sin(d * x) + e * MathUtils.cos(f * x)
        return func
    
    @staticmethod
    def polynomial(n):
        """创建多项式函数 f(x) = x^n
        
        Args:
            n: 幂次
        
        Returns:
            函数对象
        """
        def func(x):
            return MathUtils.pow(x, n)
        return func
    
    @staticmethod
    def runge_function():
        """创建龙格函数 f(x) = 1/(1 + 25x^2)
        
        Returns:
            函数对象
        """
        def func(x):
            return 1.0 / (1.0 + 25.0 * x * x)
        return func


class Sampler:
    """采样器类"""
    
    @staticmethod
    def uniform_sample(a, b, n):
        """均匀采样
        
        Args:
            a: 区间左端点
            b: 区间右端点
            n: 采样点数量（包含端点）
        
        Returns:
            采样点列表
        """
        if n == 1:
            return [(a + b) / 2.0]
        
        step = (b - a) / (n - 1)
        return [a + i * step for i in range(n)]
    
    @staticmethod
    def chebyshev_sample(a, b, n):
        """切比雪夫采样（减少龙格现象）
        
        Args:
            a: 区间左端点
            b: 区间右端点
            n: 采样点数量
        
        Returns:
            采样点列表
        """
        points = []
        for i in range(n):
            # 切比雪夫节点：x_i = cos((2i+1)π / (2n))
            theta = (2 * i + 1) * MathUtils.PI / (2 * n)
            x_cheb = MathUtils.cos(theta)
            # 映射到[a, b]区间
            x = (a + b) / 2.0 + (b - a) / 2.0 * x_cheb
            points.append(x)
        
        # 按升序排序
        points.sort()
        return points
    
    @staticmethod
    def add_noise(values, noise_level=0.01, seed=None):
        """给数据添加随机扰动
        
        Args:
            values: 原始数据列表
            noise_level: 扰动幅度（相对于数据范围的比例）
            seed: 随机种子
        
        Returns:
            添加扰动后的数据列表
        """
        if seed is not None:
            random.seed(seed)
        
        # 计算数据范围
        y_min = min(values)
        y_max = max(values)
        y_range = y_max - y_min
        
        # 添加随机扰动
        noisy_values = []
        for y in values:
            noise = (random.random() - 0.5) * 2 * noise_level * y_range
            noisy_values.append(y + noise)
        
        return noisy_values


class ErrorAnalyzer:
    """误差分析器"""
    
    @staticmethod
    def mean_absolute_error(y_true, y_pred):
        """平均绝对误差 MAE
        
        MAE = (1/n) * Σ|y_true - y_pred|
        """
        n = len(y_true)
        total_error = 0.0
        for i in range(n):
            total_error += MathUtils.abs(y_true[i] - y_pred[i])
        return total_error / n
    
    @staticmethod
    def mean_squared_error(y_true, y_pred):
        """均方误差 MSE
        
        MSE = (1/n) * Σ(y_true - y_pred)^2
        """
        n = len(y_true)
        total_error = 0.0
        for i in range(n):
            diff = y_true[i] - y_pred[i]
            total_error += diff * diff
        return total_error / n
    
    @staticmethod
    def root_mean_squared_error(y_true, y_pred):
        """均方根误差 RMSE
        
        RMSE = sqrt(MSE)
        """
        mse = ErrorAnalyzer.mean_squared_error(y_true, y_pred)
        return MathUtils.sqrt(mse)
    
    @staticmethod
    def max_absolute_error(y_true, y_pred):
        """最大绝对误差
        
        MaxAE = max|y_true - y_pred|
        """
        max_error = 0.0
        for i in range(len(y_true)):
            error = MathUtils.abs(y_true[i] - y_pred[i])
            if error > max_error:
                max_error = error
        return max_error
    
    @staticmethod
    def relative_error(y_true, y_pred):
        """相对误差
        
        RE = |y_true - y_pred| / |y_true|
        """
        relative_errors = []
        for i in range(len(y_true)):
            if MathUtils.abs(y_true[i]) > 1e-10:
                re = MathUtils.abs(y_true[i] - y_pred[i]) / MathUtils.abs(y_true[i])
                relative_errors.append(re)
            else:
                relative_errors.append(0.0)
        return relative_errors
    
    @staticmethod
    def mean_relative_error(y_true, y_pred):
        """平均相对误差"""
        relative_errors = ErrorAnalyzer.relative_error(y_true, y_pred)
        return sum(relative_errors) / len(relative_errors) if relative_errors else 0.0
    
    @staticmethod
    def compute_all_metrics(y_true, y_pred):
        """计算所有误差指标
        
        Returns:
            字典，包含各种误差指标
        """
        return {
            'MAE': ErrorAnalyzer.mean_absolute_error(y_true, y_pred),
            'MSE': ErrorAnalyzer.mean_squared_error(y_true, y_pred),
            'RMSE': ErrorAnalyzer.root_mean_squared_error(y_true, y_pred),
            'MaxAE': ErrorAnalyzer.max_absolute_error(y_true, y_pred),
            'MRE': ErrorAnalyzer.mean_relative_error(y_true, y_pred),
        }


class InterpolationTester:
    """插值方法测试器"""
    
    def __init__(self, target_func, interval, n_sample, n_test):
        """
        Args:
            target_func: 目标函数
            interval: 插值区间 (a, b)
            n_sample: 采样点数量（n+1）
            n_test: 测试点数量（m）
        """
        self.target_func = target_func
        self.a, self.b = interval
        self.n_sample = n_sample
        self.n_test = n_test
        
        # 生成采样点
        self.x_sample = Sampler.uniform_sample(self.a, self.b, n_sample)
        self.y_sample = [target_func(x) for x in self.x_sample]
        
        # 生成测试点
        self.x_test = Sampler.uniform_sample(self.a, self.b, n_test)
        self.y_test = [target_func(x) for x in self.x_test]
    
    def test_interpolation(self, interpolation_obj):
        """测试插值方法
        
        Args:
            interpolation_obj: 插值对象
        
        Returns:
            误差指标字典
        """
        # 在测试点上进行插值
        y_pred = interpolation_obj.interpolate_batch(self.x_test)
        
        # 计算误差
        metrics = ErrorAnalyzer.compute_all_metrics(self.y_test, y_pred)
        
        return metrics
    
    def test_stability(self, interpolation_class, noise_levels):
        """测试插值方法的稳定性
        
        Args:
            interpolation_class: 插值类
            noise_levels: 噪声水平列表
        
        Returns:
            各噪声水平下的误差指标
        """
        results = []
        
        for noise_level in noise_levels:
            # 添加噪声
            y_noisy = Sampler.add_noise(self.y_sample, noise_level)
            
            # 创建插值对象
            interp = interpolation_class(self.x_sample, y_noisy)
            
            # 测试
            y_pred = interp.interpolate_batch(self.x_test)
            metrics = ErrorAnalyzer.compute_all_metrics(self.y_test, y_pred)
            metrics['noise_level'] = noise_level
            
            results.append(metrics)
        
        return results


class InterpolationRemainder:
    """插值余项分析"""
    
    @staticmethod
    def lagrange_remainder_bound(f, x_points, x, n):
        """拉格朗日插值余项的理论上界估计
        
        R(x) = f(x) - P_n(x) = f^(n+1)(ξ) / (n+1)! * ∏(x - x_i)
        
        Args:
            f: 目标函数
            x_points: 插值节点
            x: 插值点
            n: 插值多项式次数
        
        Returns:
            余项上界估计
        """
        # 计算 ∏(x - x_i)
        omega = 1.0
        for xi in x_points:
            omega *= (x - xi)
        
        # 估计 f^(n+1) 的最大值（使用数值方法）
        h = 1e-4
        max_derivative = 0.0
        
        # 在插值区间内采样估计高阶导数
        a, b = min(x_points), max(x_points)
        test_points = Sampler.uniform_sample(a, b, 50)
        
        for x_test in test_points:
            # 数值计算n+1阶导数（这里简化处理）
            deriv = InterpolationRemainder._numerical_derivative(f, x_test, n + 1, h)
            if MathUtils.abs(deriv) > max_derivative:
                max_derivative = MathUtils.abs(deriv)
        
        # 计算余项上界
        factorial = MathUtils.factorial(n + 1)
        bound = max_derivative * MathUtils.abs(omega) / factorial
        
        return bound
    
    @staticmethod
    def _numerical_derivative(f, x, order, h=1e-5):
        """数值计算高阶导数
        
        使用中心差分公式递归计算
        """
        if order == 0:
            return f(x)
        elif order == 1:
            return (f(x + h) - f(x - h)) / (2 * h)
        else:
            # 递归计算
            fp = InterpolationRemainder._numerical_derivative(f, x + h, order - 1, h)
            fm = InterpolationRemainder._numerical_derivative(f, x - h, order - 1, h)
            return (fp - fm) / (2 * h)


# 测试代码
if __name__ == "__main__":
    # 测试目标函数
    print("Testing target functions:")
    f1 = TargetFunction.trigonometric(1, 1, 1, 1)
    print(f"f(π/2) = {f1(MathUtils.PI/2)}")
    
    f2 = TargetFunction.polynomial(2)
    print(f"x^2 at x=3: {f2(3)}")
    
    # 测试采样
    print("\nTesting sampling:")
    uniform_points = Sampler.uniform_sample(0, 1, 5)
    print(f"Uniform sampling: {uniform_points}")
    
    chebyshev_points = Sampler.chebyshev_sample(0, 1, 5)
    print(f"Chebyshev sampling: {chebyshev_points}")
    
    # 测试误差计算
    print("\nTesting error metrics:")
    y_true = [1.0, 2.0, 3.0, 4.0, 5.0]
    y_pred = [1.1, 2.1, 2.9, 4.2, 4.8]
    metrics = ErrorAnalyzer.compute_all_metrics(y_true, y_pred)
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")

