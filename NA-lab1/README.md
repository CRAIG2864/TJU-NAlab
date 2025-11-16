# 数值插值方法实验

> 纯Python实现的6种经典插值算法，用于数值分析实验教学

## 项目概述

本项目完整实现了6种经典插值方法，所有数学算子均手动实现（不依赖NumPy/SciPy），包含完整的实验对比、误差分析和可视化功能。

**实现的插值方法**：
- 范德蒙德插值 (Vandermonde)
- 拉格朗日插值 (Lagrange)
- 牛顿插值 (Newton)
- 差分牛顿插值 (Newton Divided Difference)
- 分段线性插值 (Piecewise Linear)
- 分段三次Hermite插值 (Piecewise Cubic Hermite)

## 快速开始

### 环境要求

```bash
Python 3.7+
```

### 安装依赖

```bash
pip install -r requirements.txt
```

依赖项：仅需 `matplotlib` 用于绘图（约3.x版本）

### 运行实验

```bash
# 运行完整实验套件
python main.py

# 单独运行实验1（方法对比）
python experiments/experiment1.py

# 单独运行实验2（龙格现象）
python experiments/experiment2.py

# 参数敏感性分析
python experiments/experiment1_extended.py
```

### 清空实验结果

```bash
# Linux/Mac
bash clean_results.sh

# Windows (手动删除)
# 删除 results/figures/ 和 results/data/ 下的所有文件
```

## 项目结构

```
lab/
├── src/                          # 核心算法实现
│   ├── math_utils.py            # 数学工具（三角函数、矩阵、线性求解器）
│   ├── interpolation.py         # 6种插值算法
│   ├── utils.py                 # 采样、误差分析、余项计算
│   ├── visualization.py         # 可视化模块
│   └── data_export.py           # 数据导出（CSV/JSON）
│
├── experiments/                 # 实验脚本
│   ├── experiment1.py          # 实验1：方法精度对比
│   ├── experiment2.py          # 实验2：龙格现象研究
│   └── experiment1_extended.py # 参数敏感性分析
│
├── results/                    # 实验结果（自动生成）
│   ├── figures/               # 可视化图表
│   ├── data/                  # 数值数据（CSV/JSON）
│   └── *.txt                  # 文本报告
│
├── main.py                    # 主程序入口
├── requirements.txt           # Python依赖
└── README.md                  # 本文档
```

## 实验说明

### 实验1：插值方法对比

**目标函数**：`f(x) = c·sin(d·x) + e·cos(f·x)`

**实验内容**：
1. 精度对比（6种方法）
2. 稳定性测试（噪声鲁棒性）
3. 参数影响（n, m, c, d, e, f）

**输出结果**：
- `exp1_comparison.png` - 插值曲线对比（分组子图）
- `exp1_comparison_grid.png` - 插值曲线对比（网格子图）
- `exp1_errors.png` - 误差柱状图
- `exp1_stability.png` - 稳定性分析
- `exp1_n_variation.png` - 采样点数影响

### 实验2：龙格现象与插值余项

**目标函数**：`f(x) = x^n`

**实验内容**：
1. 观察龙格现象（不同n值）
2. 验证插值余项理论
3. 对比均匀采样 vs Chebyshev采样

**输出结果**：
- `exp2_polynomial.png` - 多项式插值
- `exp2_runge_n*.png` - 龙格现象（n=5,10,15,20,25）
- `exp2_remainder.png` - 余项分析
- `exp2_n_comparison.png` - 采样策略对比

### 参数敏感性分析

**实验内容**：
- 系统测试参数 c, d, e, f, n, m 的影响
- 生成参数-误差关系曲线
- 特别针对采样点数n，生成插值函数对比图

**输出结果**：
- `param_*_sensitivity.png` - 各参数敏感性曲线
- `param_n_interpolation_comparison.png` - n值插值函数对比

## 核心算法

### 手动实现的数学算子

**基础运算**：
- `sin(x)`, `cos(x)` - Taylor级数展开（20项，精度~10⁻¹⁰）
- `pow(x, n)` - 快速幂算法
- `sqrt(x)` - Newton迭代法
- `factorial(n)` - 阶乘计算

**线性代数**：
- 矩阵乘法、转置
- Gaussian消元法（带部分主元选择）
- 三对角矩阵求解（Thomas算法）

**数值分析**：
- 数值微分（中心差分、单侧差分）
- 插值余项估计
- 误差度量（MAE, MSE, RMSE, MaxAE, MRE）

### 插值方法对比

| 方法 | 时间复杂度 | 空间复杂度 | 数值稳定性 | 适用场景 |
|------|-----------|-----------|-----------|---------|
| Vandermonde | O(n³) | O(n²) | 差 | n<15 |
| Lagrange | O(n²) | O(n) | 中 | 理论研究 |
| Newton | O(n²) | O(n) | 良好 | 增量节点 |
| Newton Divided Diff | O(n²) | O(n) | 良好 | 等距采样 |
| Piecewise Linear | O(n) | O(n) | 优秀 | 大规模数据 |
| Piecewise Hermite | O(n) | O(n) | 优秀 | 高精度+稳定 |

## 实验结果

**典型误差水平**（n=15, 目标函数：sin+cos组合）：

| 方法 | MAE | RMSE |
|------|-----|------|
| 全局多项式方法 | ~10⁻¹⁰ | ~10⁻¹⁰ |
| Piecewise Hermite | ~10⁻⁴ | ~10⁻³ |
| Piecewise Linear | ~10⁻³ | ~10⁻³ |

**关键发现**：
- 全局多项式方法（Vandermonde/Lagrange/Newton）数学等价，误差相同
- 分段Hermite插值：精度与稳定性平衡最佳
- 龙格现象：随n增大在端点剧烈振荡，Chebyshev节点可缓解

## 配置说明

### 修改实验参数

编辑 `experiments/experiment1.py` 或 `experiments/experiment2.py`：

```python
# experiment1.py 第62-70行
default_config = {
    'a': 0.0,                      # 区间左端点
    'b': 1.0,                      # 区间右端点
    'c': 1.0,                      # sin项系数
    'd': MathUtils.PI,             # sin项频率
    'e': 0.5,                      # cos项系数
    'f': 2.0 * MathUtils.PI,       # cos项频率
    'n_sample': 15,                # 采样点数
    'n_test': 100                  # 测试点数
}
```

### 数据导出

所有数值数据自动保存在 `results/data/`：
- CSV格式：插值数据、误差指标、参数扫描结果
- JSON格式：实验配置、稳定性测试结果

## 注意事项

⚠️ **性能限制**：手动实现的算法比NumPy慢，适合教学和小规模实验（n<100）

⚠️ **数值稳定性**：
- Vandermonde方法：建议 n < 15
- 高次多项式插值：注意龙格现象

⚠️ **图表生成**：使用matplotlib非交互后端（Agg），适用于无GUI环境

## 技术细节

### 关键模块说明

**src/math_utils.py**
- `MathUtils` 类：提供所有基础数学运算
- 无外部数学库依赖，完全手动实现

**src/interpolation.py**
- 6个插值类，统一接口：`fit()` 和 `interpolate()`
- 工厂函数 `create_interpolation()` 便捷创建

**src/utils.py**
- `TargetFunction`：目标函数生成器
- `Sampler`：均匀采样、Chebyshev采样
- `ErrorAnalyzer`：5种误差指标
- `InterpolationRemainder`：余项计算

**src/visualization.py**
- `Plotter` 类：所有绘图功能
- 三种对比图风格：单图、分组子图、网格子图

**src/data_export.py**
- `DataExporter` 类：统一数据导出接口
- 支持CSV和JSON格式

## 常见问题

**Q: 为什么不用NumPy？**  
A: 教学目的，帮助理解算法原理和数值计算细节。

**Q: 如何增加新的插值方法？**  
A: 在 `src/interpolation.py` 中实现新类，继承基类接口，在 `create_interpolation()` 中注册。

**Q: 图片在哪里？**  
A: 运行实验后自动生成在 `results/figures/` 目录。

**Q: 如何调整图片质量？**  
A: 修改 `src/visualization.py` 中的 `dpi=300` 参数。

## 许可

本项目仅用于学习和研究目的。

---

**最后更新**: 2024-10
