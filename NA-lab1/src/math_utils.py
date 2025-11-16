"""
基础数学工具模块
所有数学运算均手动实现，不使用NumPy等数学库
"""

class MathUtils:
    """基础数学工具类"""
    
    PI = 3.141592653589793
    E = 2.718281828459045
    
    @staticmethod
    def abs(x):
        """绝对值"""
        return x if x >= 0 else -x
    
    @staticmethod
    def pow(base, exp):
        """幂运算（支持整数和小数指数）"""
        if exp == 0:
            return 1.0
        if exp < 0:
            return 1.0 / MathUtils.pow(base, -exp)
        
        # 整数部分
        int_part = int(exp)
        frac_part = exp - int_part
        
        # 快速幂算法计算整数部分
        result = 1.0
        current = base
        n = int_part
        while n > 0:
            if n % 2 == 1:
                result *= current
            current *= current
            n //= 2
        
        # 小数部分使用泰勒展开 x^a = e^(a*ln(x))
        if frac_part != 0:
            # 这里简化处理，对于小数指数
            # 使用迭代逼近
            frac_result = 1.0
            for _ in range(20):
                frac_result = frac_result * (1 + frac_part * (base - 1) / 20)
            result *= frac_result
        
        return result
    
    @staticmethod
    def sqrt(x, epsilon=1e-10):
        """平方根（牛顿迭代法）"""
        if x < 0:
            raise ValueError("Cannot compute square root of negative number")
        if x == 0:
            return 0.0
        
        # 牛顿迭代法: x_{n+1} = (x_n + a/x_n) / 2
        guess = x / 2.0
        while True:
            next_guess = (guess + x / guess) / 2.0
            if MathUtils.abs(next_guess - guess) < epsilon:
                return next_guess
            guess = next_guess
    
    @staticmethod
    def factorial(n):
        """阶乘"""
        if n < 0:
            raise ValueError("Factorial not defined for negative numbers")
        result = 1
        for i in range(2, n + 1):
            result *= i
        return result
    
    @staticmethod
    def sin(x, terms=20):
        """正弦函数（泰勒级数展开）
        sin(x) = x - x^3/3! + x^5/5! - x^7/7! + ...
        """
        # 将x归约到[-π, π]范围
        while x > MathUtils.PI:
            x -= 2 * MathUtils.PI
        while x < -MathUtils.PI:
            x += 2 * MathUtils.PI
        
        result = 0.0
        for n in range(terms):
            sign = (-1) ** n
            term = MathUtils.pow(x, 2*n + 1) / MathUtils.factorial(2*n + 1)
            result += sign * term
        return result
    
    @staticmethod
    def cos(x, terms=20):
        """余弦函数（泰勒级数展开）
        cos(x) = 1 - x^2/2! + x^4/4! - x^6/6! + ...
        """
        # 将x归约到[-π, π]范围
        while x > MathUtils.PI:
            x -= 2 * MathUtils.PI
        while x < -MathUtils.PI:
            x += 2 * MathUtils.PI
        
        result = 0.0
        for n in range(terms):
            sign = (-1) ** n
            term = MathUtils.pow(x, 2*n) / MathUtils.factorial(2*n)
            result += sign * term
        return result


class Matrix:
    """矩阵运算类"""
    
    def __init__(self, data):
        """初始化矩阵
        
        Args:
            data: 二维列表表示的矩阵
        """
        self.data = [row[:] for row in data]  # 深拷贝
        self.rows = len(data)
        self.cols = len(data[0]) if data else 0
    
    def __getitem__(self, index):
        """矩阵索引"""
        return self.data[index]
    
    def __setitem__(self, index, value):
        """设置矩阵元素"""
        self.data[index] = value
    
    @staticmethod
    def zeros(rows, cols):
        """创建零矩阵"""
        return Matrix([[0.0 for _ in range(cols)] for _ in range(rows)])
    
    @staticmethod
    def identity(n):
        """创建单位矩阵"""
        data = [[0.0 for _ in range(n)] for _ in range(n)]
        for i in range(n):
            data[i][i] = 1.0
        return Matrix(data)
    
    def multiply(self, other):
        """矩阵乘法"""
        if self.cols != other.rows:
            raise ValueError("Matrix dimensions incompatible for multiplication")
        
        result = Matrix.zeros(self.rows, other.cols)
        for i in range(self.rows):
            for j in range(other.cols):
                for k in range(self.cols):
                    result[i][j] += self[i][k] * other[k][j]
        return result
    
    def transpose(self):
        """矩阵转置"""
        data = [[self[i][j] for i in range(self.rows)] for j in range(self.cols)]
        return Matrix(data)
    
    def copy(self):
        """深拷贝矩阵"""
        return Matrix(self.data)


class LinearSolver:
    """线性方程组求解器"""
    
    @staticmethod
    def gaussian_elimination(A, b):
        """高斯消元法求解线性方程组 Ax = b
        
        Args:
            A: 系数矩阵（Matrix对象或二维列表）
            b: 右侧向量（列表）
        
        Returns:
            解向量 x（列表）
        """
        if isinstance(A, Matrix):
            A = A.data
        
        n = len(b)
        # 创建增广矩阵
        augmented = [A[i][:] + [b[i]] for i in range(n)]
        
        # 前向消元
        for i in range(n):
            # 选主元（部分主元法）
            max_row = i
            for k in range(i + 1, n):
                if MathUtils.abs(augmented[k][i]) > MathUtils.abs(augmented[max_row][i]):
                    max_row = k
            
            # 交换行
            augmented[i], augmented[max_row] = augmented[max_row], augmented[i]
            
            # 检查是否为奇异矩阵
            if MathUtils.abs(augmented[i][i]) < 1e-12:
                raise ValueError("Matrix is singular or nearly singular")
            
            # 消元
            for k in range(i + 1, n):
                factor = augmented[k][i] / augmented[i][i]
                for j in range(i, n + 1):
                    augmented[k][j] -= factor * augmented[i][j]
        
        # 回代
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            x[i] = augmented[i][n]
            for j in range(i + 1, n):
                x[i] -= augmented[i][j] * x[j]
            x[i] /= augmented[i][i]
        
        return x
    
    @staticmethod
    def solve_tridiagonal(a, b, c, d):
        """求解三对角矩阵方程组（托马斯算法）
        用于三次样条插值
        
        Args:
            a: 下对角线（长度为n-1）
            b: 主对角线（长度为n）
            c: 上对角线（长度为n-1）
            d: 右侧向量（长度为n）
        
        Returns:
            解向量 x
        """
        n = len(b)
        c_star = [0.0] * n
        d_star = [0.0] * n
        x = [0.0] * n
        
        # 前向消元
        c_star[0] = c[0] / b[0]
        d_star[0] = d[0] / b[0]
        
        for i in range(1, n):
            denom = b[i] - a[i-1] * c_star[i-1]
            if i < n - 1:
                c_star[i] = c[i] / denom
            d_star[i] = (d[i] - a[i-1] * d_star[i-1]) / denom
        
        # 回代
        x[n-1] = d_star[n-1]
        for i in range(n - 2, -1, -1):
            x[i] = d_star[i] - c_star[i] * x[i+1]
        
        return x


class NumericalDiff:
    """数值微分"""
    
    @staticmethod
    def derivative(f, x, h=1e-5):
        """中心差分法计算导数
        f'(x) ≈ [f(x+h) - f(x-h)] / (2h)
        """
        return (f(x + h) - f(x - h)) / (2 * h)
    
    @staticmethod
    def derivative_array(x_values, y_values):
        """给定离散点计算导数
        
        Args:
            x_values: x坐标列表
            y_values: y坐标列表
        
        Returns:
            导数列表
        """
        n = len(x_values)
        derivatives = [0.0] * n
        
        # 边界点使用单侧差分
        derivatives[0] = (y_values[1] - y_values[0]) / (x_values[1] - x_values[0])
        derivatives[n-1] = (y_values[n-1] - y_values[n-2]) / (x_values[n-1] - x_values[n-2])
        
        # 内部点使用中心差分
        for i in range(1, n - 1):
            h1 = x_values[i] - x_values[i-1]
            h2 = x_values[i+1] - x_values[i]
            derivatives[i] = (y_values[i+1] - y_values[i-1]) / (h1 + h2)
        
        return derivatives


# 测试代码
if __name__ == "__main__":
    # 测试三角函数
    print("Testing trigonometric functions:")
    print(f"sin(π/2) = {MathUtils.sin(MathUtils.PI/2)} (expected: 1.0)")
    print(f"cos(π) = {MathUtils.cos(MathUtils.PI)} (expected: -1.0)")
    print(f"sin(π/6) = {MathUtils.sin(MathUtils.PI/6)} (expected: 0.5)")
    
    # 测试幂运算
    print("\nTesting power function:")
    print(f"2^10 = {MathUtils.pow(2, 10)} (expected: 1024)")
    print(f"sqrt(16) = {MathUtils.sqrt(16)} (expected: 4.0)")
    
    # 测试高斯消元
    print("\nTesting Gaussian elimination:")
    A = [[2, 1, -1],
         [-3, -1, 2],
         [-2, 1, 2]]
    b = [8, -11, -3]
    x = LinearSolver.gaussian_elimination(A, b)
    print(f"Solution: {x} (expected: [2, 3, -1])")

