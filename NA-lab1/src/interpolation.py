"""
插值算法实现模块
包含6种插值方法，所有算法均手动实现
"""

from .math_utils import MathUtils, Matrix, LinearSolver, NumericalDiff


class VandermondeInterpolation:
    """范德蒙德插值"""
    
    def __init__(self, x_points, y_points):
        """
        Args:
            x_points: 插值节点的x坐标
            y_points: 插值节点的y坐标
        """
        self.x_points = x_points
        self.y_points = y_points
        self.n = len(x_points)
        self.coefficients = self._compute_coefficients()
    
    def _compute_coefficients(self):
        """构造范德蒙德矩阵并求解系数"""
        # 构造范德蒙德矩阵 V[i][j] = x_i^j
        V = []
        for i in range(self.n):
            row = []
            for j in range(self.n):
                row.append(MathUtils.pow(self.x_points[i], j))
            V.append(row)
        
        # 求解 V * a = y
        coefficients = LinearSolver.gaussian_elimination(V, self.y_points)
        return coefficients
    
    def interpolate(self, x):
        """在点x处进行插值
        
        Args:
            x: 插值点
        
        Returns:
            插值结果
        """
        result = 0.0
        for i in range(self.n):
            result += self.coefficients[i] * MathUtils.pow(x, i)
        return result
    
    def interpolate_batch(self, x_values):
        """批量插值"""
        return [self.interpolate(x) for x in x_values]


class LagrangeInterpolation:
    """拉格朗日插值"""
    
    def __init__(self, x_points, y_points):
        """
        Args:
            x_points: 插值节点的x坐标
            y_points: 插值节点的y坐标
        """
        self.x_points = x_points
        self.y_points = y_points
        self.n = len(x_points)
    
    def _lagrange_basis(self, x, i):
        """计算第i个拉格朗日基函数 L_i(x)
        
        L_i(x) = ∏(j≠i) (x - x_j) / (x_i - x_j)
        """
        result = 1.0
        for j in range(self.n):
            if j != i:
                result *= (x - self.x_points[j]) / (self.x_points[i] - self.x_points[j])
        return result
    
    def interpolate(self, x):
        """在点x处进行插值
        
        L(x) = Σ y_i * L_i(x)
        """
        result = 0.0
        for i in range(self.n):
            result += self.y_points[i] * self._lagrange_basis(x, i)
        return result
    
    def interpolate_batch(self, x_values):
        """批量插值"""
        return [self.interpolate(x) for x in x_values]


class NewtonInterpolation:
    """牛顿插值（差商法）"""
    
    def __init__(self, x_points, y_points):
        """
        Args:
            x_points: 插值节点的x坐标
            y_points: 插值节点的y坐标
        """
        self.x_points = x_points
        self.y_points = y_points
        self.n = len(x_points)
        self.divided_differences = self._compute_divided_differences()
    
    def _compute_divided_differences(self):
        """计算差商表
        
        差商定义：
        f[x_i] = y_i
        f[x_i, x_{i+1}] = (f[x_{i+1}] - f[x_i]) / (x_{i+1} - x_i)
        f[x_i, x_{i+1}, x_{i+2}] = (f[x_{i+1}, x_{i+2}] - f[x_i, x_{i+1}]) / (x_{i+2} - x_i)
        """
        # 差商表，dd[i][j]表示f[x_i, x_{i+1}, ..., x_{i+j}]
        dd = [[0.0 for _ in range(self.n)] for _ in range(self.n)]
        
        # 初始化第0列
        for i in range(self.n):
            dd[i][0] = self.y_points[i]
        
        # 计算高阶差商
        for j in range(1, self.n):
            for i in range(self.n - j):
                dd[i][j] = (dd[i+1][j-1] - dd[i][j-1]) / (self.x_points[i+j] - self.x_points[i])
        
        # 返回第一行（所需的差商系数）
        return [dd[0][j] for j in range(self.n)]
    
    def interpolate(self, x):
        """在点x处进行插值
        
        N(x) = f[x_0] + f[x_0,x_1](x-x_0) + f[x_0,x_1,x_2](x-x_0)(x-x_1) + ...
        """
        result = self.divided_differences[0]
        product = 1.0
        for i in range(1, self.n):
            product *= (x - self.x_points[i-1])
            result += self.divided_differences[i] * product
        return result
    
    def interpolate_batch(self, x_values):
        """批量插值"""
        return [self.interpolate(x) for x in x_values]


class NewtonDividedDifferenceInterpolation:
    """差分牛顿插值（均匀采样优化版）"""
    
    def __init__(self, x_points, y_points):
        """
        Args:
            x_points: 插值节点的x坐标（应为等距节点）
            y_points: 插值节点的y坐标
        """
        self.x_points = x_points
        self.y_points = y_points
        self.n = len(x_points)
        
        # 检查是否为等距节点
        if self.n > 1:
            self.h = x_points[1] - x_points[0]
            for i in range(2, self.n):
                if MathUtils.abs((x_points[i] - x_points[i-1]) - self.h) > 1e-10:
                    print("Warning: Points are not uniformly spaced")
        
        self.forward_differences = self._compute_forward_differences()
    
    def _compute_forward_differences(self):
        """计算前向差分表
        
        Δ^0 f_i = f_i
        Δ^1 f_i = f_{i+1} - f_i
        Δ^k f_i = Δ^{k-1} f_{i+1} - Δ^{k-1} f_i
        """
        # 差分表
        diff = [[0.0 for _ in range(self.n)] for _ in range(self.n)]
        
        # 初始化第0列
        for i in range(self.n):
            diff[i][0] = self.y_points[i]
        
        # 计算高阶差分
        for j in range(1, self.n):
            for i in range(self.n - j):
                diff[i][j] = diff[i+1][j-1] - diff[i][j-1]
        
        # 返回第一行
        return [diff[0][j] for j in range(self.n)]
    
    def interpolate(self, x):
        """在点x处进行插值（牛顿前向插值公式）
        
        N(x) = f_0 + Δf_0 * s + Δ^2f_0 * s(s-1)/2! + ...
        其中 s = (x - x_0) / h
        """
        s = (x - self.x_points[0]) / self.h
        result = self.forward_differences[0]
        
        # 计算二项式系数 C(s, k) = s(s-1)...(s-k+1) / k!
        binom_coef = 1.0
        for k in range(1, self.n):
            binom_coef *= (s - k + 1) / k
            result += self.forward_differences[k] * binom_coef
        
        return result
    
    def interpolate_batch(self, x_values):
        """批量插值"""
        return [self.interpolate(x) for x in x_values]


class PiecewiseLinearInterpolation:
    """分段线性插值"""
    
    def __init__(self, x_points, y_points):
        """
        Args:
            x_points: 插值节点的x坐标（应按升序排列）
            y_points: 插值节点的y坐标
        """
        self.x_points = x_points
        self.y_points = y_points
        self.n = len(x_points)
    
    def interpolate(self, x):
        """在点x处进行插值
        
        在区间[x_i, x_{i+1}]内：
        L(x) = y_i + (y_{i+1} - y_i) / (x_{i+1} - x_i) * (x - x_i)
        """
        # 边界处理
        if x <= self.x_points[0]:
            return self.y_points[0]
        if x >= self.x_points[-1]:
            return self.y_points[-1]
        
        # 找到x所在的区间
        for i in range(self.n - 1):
            if self.x_points[i] <= x <= self.x_points[i+1]:
                # 线性插值
                t = (x - self.x_points[i]) / (self.x_points[i+1] - self.x_points[i])
                return self.y_points[i] + t * (self.y_points[i+1] - self.y_points[i])
        
        return self.y_points[-1]
    
    def interpolate_batch(self, x_values):
        """批量插值"""
        return [self.interpolate(x) for x in x_values]


class PiecewiseCubicHermiteInterpolation:
    """分段三次Hermite插值"""
    
    def __init__(self, x_points, y_points, derivatives=None):
        """
        Args:
            x_points: 插值节点的x坐标（应按升序排列）
            y_points: 插值节点的y坐标
            derivatives: 节点处的导数值（可选，如不提供则自动计算）
        """
        self.x_points = x_points
        self.y_points = y_points
        self.n = len(x_points)
        
        # 如果没有提供导数，使用数值方法计算
        if derivatives is None:
            self.derivatives = NumericalDiff.derivative_array(x_points, y_points)
        else:
            self.derivatives = derivatives
    
    def _hermite_basis(self, t):
        """三次Hermite基函数
        
        H_0(t) = 2t^3 - 3t^2 + 1
        H_1(t) = -2t^3 + 3t^2
        H_2(t) = t^3 - 2t^2 + t
        H_3(t) = t^3 - t^2
        """
        t2 = t * t
        t3 = t2 * t
        
        h0 = 2*t3 - 3*t2 + 1
        h1 = -2*t3 + 3*t2
        h2 = t3 - 2*t2 + t
        h3 = t3 - t2
        
        return h0, h1, h2, h3
    
    def interpolate(self, x):
        """在点x处进行插值
        
        在区间[x_i, x_{i+1}]内：
        H(x) = y_i*H_0(t) + y_{i+1}*H_1(t) + h*m_i*H_2(t) + h*m_{i+1}*H_3(t)
        其中 t = (x - x_i) / h, h = x_{i+1} - x_i, m_i = f'(x_i)
        """
        # 边界处理
        if x <= self.x_points[0]:
            return self.y_points[0]
        if x >= self.x_points[-1]:
            return self.y_points[-1]
        
        # 找到x所在的区间
        for i in range(self.n - 1):
            if self.x_points[i] <= x <= self.x_points[i+1]:
                h = self.x_points[i+1] - self.x_points[i]
                t = (x - self.x_points[i]) / h
                
                # 计算基函数
                h0, h1, h2, h3 = self._hermite_basis(t)
                
                # 计算插值结果
                result = (self.y_points[i] * h0 + 
                         self.y_points[i+1] * h1 + 
                         h * self.derivatives[i] * h2 + 
                         h * self.derivatives[i+1] * h3)
                return result
        
        return self.y_points[-1]
    
    def interpolate_batch(self, x_values):
        """批量插值"""
        return [self.interpolate(x) for x in x_values]


# 工厂函数
def create_interpolation(method, x_points, y_points, **kwargs):
    """创建插值对象的工厂函数
    
    Args:
        method: 插值方法名称
            'vandermonde' - 范德蒙德插值
            'lagrange' - 拉格朗日插值
            'newton' - 牛顿插值
            'newton_diff' - 差分牛顿插值
            'piecewise_linear' - 分段线性插值
            'piecewise_hermite' - 分段三次Hermite插值
        x_points: 插值节点的x坐标
        y_points: 插值节点的y坐标
        **kwargs: 其他参数
    
    Returns:
        插值对象
    """
    methods = {
        'vandermonde': VandermondeInterpolation,
        'lagrange': LagrangeInterpolation,
        'newton': NewtonInterpolation,
        'newton_diff': NewtonDividedDifferenceInterpolation,
        'piecewise_linear': PiecewiseLinearInterpolation,
        'piecewise_hermite': PiecewiseCubicHermiteInterpolation,
    }
    
    if method not in methods:
        raise ValueError(f"Unknown interpolation method: {method}")
    
    return methods[method](x_points, y_points, **kwargs)


# 测试代码
if __name__ == "__main__":
    # 测试数据
    x_points = [0, 1, 2, 3, 4]
    y_points = [0, 1, 4, 9, 16]  # y = x^2
    
    print("Testing interpolation methods on y = x^2")
    print("=" * 60)
    
    test_x = 2.5
    expected = test_x ** 2
    
    methods = ['vandermonde', 'lagrange', 'newton', 'piecewise_linear', 'piecewise_hermite']
    
    for method in methods:
        interp = create_interpolation(method, x_points, y_points)
        result = interp.interpolate(test_x)
        error = MathUtils.abs(result - expected)
        print(f"{method:20s}: {result:.6f} (error: {error:.6e})")

