# 数值分析实验5 - 迭代法求解线性方程组

## 实验结果

### 任务1：基本测试结果
| 方法 | 迭代次数 | 残差范数 | 收敛性 |
|------|---------|---------|--------|
| 高斯-塞德尔 (ω=1.0) | 25 | 7.676e-08 | ✅ 收敛 |
| SOR (ω=1.2) | 14 | 9.058e-08 | ✅ 收敛 |

**性能提升**：SOR迭代相比高斯-塞德尔快 **44%**

### 任务2：最佳松弛因子
- **最佳值**：ω* = 1.18
- **最少迭代次数**：14次
- **收敛率**：96.0% (95/99个测试值)
- **最佳区间**：ω ∈ [1.1, 1.3]

## 运行说明

### 1. 运行主程序
```bash
python iterative_methods.py
```
**输出**：
- `task1_results.txt` - 任务1详细结果（高精度解向量）
- `task2_results.txt` - 任务2完整搜索数据（99个ω值）
- `omega_results.txt` - CSV格式数据（供绘图使用）

### 2. 生成可视化图表
```bash
python plot_results.py
```
**输出**：
- `omega_analysis.png` - 高分辨率图表（600 DPI，科研顶刊风格）

## 文件结构
```
NA-lab5/
├── README.md                # 本文件
├── project.txt              # 实验要求和数据
├── 实验报告.md              # 详细实验报告
├── iterative_methods.py     # 主程序（纯Python实现）
├── plot_results.py          # 可视化脚本（英文顶刊风格）
├── task1_results.txt        # 任务1结果
├── task2_results.txt        # 任务2结果
├── omega_results.txt        # 搜索数据（CSV）
└── omega_analysis.png       # 结果图表
```

## 核心算法

### 高斯-塞德尔迭代
```
x_i^(k+1) = (b_i - Σ(j<i) a_ij·x_j^(k+1) - Σ(j>i) a_ij·x_j^(k)) / a_ii
```

### SOR迭代
```
x_GS = Gauss-Seidel步
x^(k+1) = ω·x_GS + (1-ω)·x^(k)
```
