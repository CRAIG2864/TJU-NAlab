"""
插值实验项目 - 主程序
支持交互式配置和批量运行实验
"""

import sys
import os

# 获取项目根目录（main.py所在目录）
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
FIGURES_DIR = os.path.join(RESULTS_DIR, 'figures')
DATA_DIR = os.path.join(RESULTS_DIR, 'data')

from src import MathUtils
from experiments.experiment1 import Experiment1
from experiments.experiment2 import Experiment2


class InterpolationExperimentSuite:
    """插值实验套件"""
    
    def __init__(self):
        """初始化实验套件"""
        self.exp1_config = None
        self.exp2_config = None
    
    def print_banner(self):
        """打印欢迎信息"""
        print("\n" + "=" * 80)
        print(" " * 20 + "插值方法实验系统")
        print(" " * 15 + "Interpolation Methods Experiment System")
        print("=" * 80)
        print("\n本系统实现了6种插值方法，所有数学算子均手动实现")
        print("\n插值方法:")
        print("  1. 范德蒙德插值 (Vandermonde Interpolation)")
        print("  2. 拉格朗日插值 (Lagrange Interpolation)")
        print("  3. 牛顿插值 (Newton Interpolation)")
        print("  4. 差分牛顿插值 (Newton Divided Difference)")
        print("  5. 分段线性插值 (Piecewise Linear Interpolation)")
        print("  6. 分段三次Hermite插值 (Piecewise Cubic Hermite Interpolation)")
        print("\n实验任务:")
        print("  实验1: 多种插值方法的精度和稳定性对比")
        print("  实验2: 龙格现象分析与插值余项研究")
        print("=" * 80 + "\n")
    
    def get_default_config1(self):
        """获取实验1的默认配置（工程常用配置）"""
        return {
            'a': 0.0,              # 区间左端点
            'b': 1.0,              # 区间右端点
            'c': 1.0,              # sin项系数
            'd': MathUtils.PI,     # sin项频率（1个周期）
            'e': 0.5,              # cos项系数（振幅稍小）
            'f': 2.0 * MathUtils.PI,  # cos项频率（2个周期）
            'n_sample': 15,        # 采样点数（工程常用10-20个）
            'n_test': 100          # 测试点数（足够评估误差）
        }
    
    def get_default_config2(self):
        """获取实验2的默认配置（工程常用配置）"""
        return {
            'a': -1.0,             # 区间左端点（对称区间）
            'b': 1.0,              # 区间右端点
            'n': 5,                # 多项式次数（避免过高次）
            'm': 12,               # 采样点数（m > n+1，满足插值要求）
            'n_test': 100          # 测试点数
        }
    
    def configure_experiment1(self, interactive=False):
        """配置实验1
        
        Args:
            interactive: 是否交互式配置
        """
        config = self.get_default_config1()
        
        if interactive:
            print("\n配置实验1参数:")
            print("目标函数: f(x) = c*sin(d*x) + e*cos(f*x)")
            print(f"当前默认值: c={config['c']}, d={config['d']}, "
                  f"e={config['e']}, f={config['f']}")
            
            try:
                use_default = input("是否使用默认配置？(y/n): ").strip().lower()
                if use_default != 'y':
                    config['a'] = float(input(f"区间左端点 a (默认{config['a']}): ") or config['a'])
                    config['b'] = float(input(f"区间右端点 b (默认{config['b']:.4f}): ") or config['b'])
                    config['c'] = float(input(f"参数 c (默认{config['c']}): ") or config['c'])
                    config['d'] = float(input(f"参数 d (默认{config['d']}): ") or config['d'])
                    config['e'] = float(input(f"参数 e (默认{config['e']}): ") or config['e'])
                    config['f'] = float(input(f"参数 f (默认{config['f']}): ") or config['f'])
                    config['n_sample'] = int(input(f"采样点数 (默认{config['n_sample']}): ") 
                                           or config['n_sample'])
                    config['n_test'] = int(input(f"测试点数 (默认{config['n_test']}): ") 
                                         or config['n_test'])
            except (ValueError, KeyboardInterrupt):
                print("\n输入错误，使用默认配置")
        
        self.exp1_config = config
        return config
    
    def configure_experiment2(self, interactive=False):
        """配置实验2
        
        Args:
            interactive: 是否交互式配置
        """
        config = self.get_default_config2()
        
        if interactive:
            print("\n配置实验2参数:")
            print("目标函数: f(x) = x^n")
            print(f"当前默认值: n={config['n']}, m={config['m']}")
            
            try:
                use_default = input("是否使用默认配置？(y/n): ").strip().lower()
                if use_default != 'y':
                    config['a'] = float(input(f"区间左端点 a (默认{config['a']}): ") or config['a'])
                    config['b'] = float(input(f"区间右端点 b (默认{config['b']}): ") or config['b'])
                    config['n'] = int(input(f"多项式次数 n (默认{config['n']}): ") or config['n'])
                    config['m'] = int(input(f"采样点数 m (默认{config['m']}): ") or config['m'])
                    config['n_test'] = int(input(f"测试点数 (默认{config['n_test']}): ") 
                                         or config['n_test'])
            except (ValueError, KeyboardInterrupt):
                print("\n输入错误，使用默认配置")
        
        self.exp2_config = config
        return config
    
    def run_experiment1(self):
        """运行实验1"""
        if self.exp1_config is None:
            self.configure_experiment1()
        
        exp1 = Experiment1(self.exp1_config)
        results = exp1.run_all()
        return results
    
    def run_experiment2(self):
        """运行实验2"""
        if self.exp2_config is None:
            self.configure_experiment2()
        
        exp2 = Experiment2(self.exp2_config)
        results = exp2.run_all()
        return results
    
    def run_all_experiments(self, interactive=False):
        """运行所有实验
        
        Args:
            interactive: 是否交互式配置
        """
        self.print_banner()
        
        # 配置实验
        self.configure_experiment1(interactive)
        self.configure_experiment2(interactive)
        
        # 创建结果目录
        os.makedirs(FIGURES_DIR, exist_ok=True)
        os.makedirs(DATA_DIR, exist_ok=True)
        print(f"\n结果将保存到: {RESULTS_DIR}")
        
        # 运行实验1
        print("\n" + ">" * 80)
        print("开始运行实验1...")
        print(">" * 80 + "\n")
        results1 = self.run_experiment1()
        
        # 运行实验2
        print("\n" + ">" * 80)
        print("开始运行实验2...")
        print(">" * 80 + "\n")
        results2 = self.run_experiment2()
        
        # 生成总结报告
        self.generate_summary_report(results1, results2)
        
        return results1, results2
    
    def generate_summary_report(self, results1, results2):
        """生成总结报告"""
        print("\n" + "=" * 80)
        print(" " * 30 + "实验总结报告")
        print("=" * 80 + "\n")
        
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("插值方法实验总结报告")
        report_lines.append("=" * 80)
        report_lines.append("")
        
        # 实验1总结
        report_lines.append("实验1: 多种插值方法对比")
        report_lines.append("-" * 80)
        report_lines.append(f"目标函数: f(x) = {self.exp1_config['c']}*sin({self.exp1_config['d']}*x) "
                          f"+ {self.exp1_config['e']}*cos({self.exp1_config['f']}*x)")
        report_lines.append(f"区间: [{self.exp1_config['a']}, {self.exp1_config['b']:.4f}]")
        report_lines.append(f"采样点数: {self.exp1_config['n_sample']}")
        report_lines.append("")
        
        if 'accuracy' in results1:
            report_lines.append("精度对比结果:")
            for method, metrics in results1['accuracy'].items():
                report_lines.append(f"  {method:25s}: MAE={metrics['MAE']:.6e}, "
                                  f"RMSE={metrics['RMSE']:.6e}")
            report_lines.append("")
        
        # 实验2总结
        report_lines.append("实验2: 龙格现象与插值余项分析")
        report_lines.append("-" * 80)
        report_lines.append(f"目标函数: f(x) = x^{self.exp2_config['n']}")
        report_lines.append(f"区间: [{self.exp2_config['a']}, {self.exp2_config['b']}]")
        report_lines.append(f"采样点数: {self.exp2_config['m']}")
        report_lines.append("")
        
        report_lines.append("=" * 80)
        report_lines.append("结果文件:")
        report_lines.append("  - 图表: results/figures/")
        report_lines.append("  - 数据: results/data/")
        report_lines.append("=" * 80)
        
        # 打印并保存报告
        report = "\n".join(report_lines)
        print(report)
        
        report_path = os.path.join(RESULTS_DIR, 'summary_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"\n✓ 总结报告已保存到: {report_path}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='插值方法实验系统')
    parser.add_argument('--exp', type=int, choices=[1, 2], 
                       help='运行指定实验 (1或2)，不指定则运行全部')
    parser.add_argument('--interactive', '-i', action='store_true',
                       help='交互式配置参数')
    parser.add_argument('--quick', '-q', action='store_true',
                       help='快速测试模式（减少计算量）')
    
    args = parser.parse_args()
    
    # 创建实验套件
    suite = InterpolationExperimentSuite()
    
    # 快速测试模式
    if args.quick:
        print("\n[快速测试模式]")
        suite.exp1_config = {
            'a': 0.0, 'b': 1.0, 'c': 1.0, 'd': MathUtils.PI, 
            'e': 0.5, 'f': 2.0 * MathUtils.PI, 'n_sample': 8, 'n_test': 50
        }
        suite.exp2_config = {
            'a': -1.0, 'b': 1.0, 'n': 3, 'm': 8, 'n_test': 50
        }
    
    try:
        if args.exp == 1:
            # 只运行实验1
            suite.configure_experiment1(args.interactive)
            suite.run_experiment1()
        
        elif args.exp == 2:
            # 只运行实验2
            suite.configure_experiment2(args.interactive)
            suite.run_experiment2()
        
        else:
            # 运行所有实验
            suite.run_all_experiments(args.interactive)
    
    except KeyboardInterrupt:
        print("\n\n实验被用户中断")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n实验运行出错: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

