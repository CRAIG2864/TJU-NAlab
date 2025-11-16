"""
数据导出模块
将实验结果保存为CSV和JSON格式
"""

import json
import os


class DataExporter:
    """数据导出器"""
    
    @staticmethod
    def save_interpolation_data(x_sample, y_sample, x_test, y_test, 
                                interpolation_results, save_path):
        """保存插值数据为CSV
        
        Args:
            x_sample: 采样点x坐标
            y_sample: 采样点y坐标
            x_test: 测试点x坐标
            y_test: 真实函数值
            interpolation_results: 字典 {方法名: 插值结果}
            save_path: 保存路径（.csv文件）
        """
        lines = []
        
        # 表头
        header = ['x_test', 'y_true'] + list(interpolation_results.keys())
        lines.append(','.join(header))
        
        # 数据行
        for i in range(len(x_test)):
            row = [f'{x_test[i]:.10f}', f'{y_test[i]:.10f}']
            for method_name in interpolation_results.keys():
                y_interp = interpolation_results[method_name][i]
                row.append(f'{y_interp:.10f}')
            lines.append(','.join(row))
        
        # 保存
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        
        print(f"  ✓ 插值数据已保存: {save_path}")
    
    @staticmethod
    def save_sample_points(x_sample, y_sample, save_path):
        """保存采样点数据
        
        Args:
            x_sample: 采样点x坐标
            y_sample: 采样点y坐标
            save_path: 保存路径（.csv文件）
        """
        lines = ['x,y']
        for i in range(len(x_sample)):
            lines.append(f'{x_sample[i]:.10f},{y_sample[i]:.10f}')
        
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        
        print(f"  ✓ 采样点数据已保存: {save_path}")
    
    @staticmethod
    def save_error_metrics(error_data, save_path):
        """保存误差指标为JSON
        
        Args:
            error_data: 字典 {方法名: 误差指标字典}
            save_path: 保存路径（.json文件）
        """
        # 转换为可序列化的格式
        data_to_save = {}
        for method, metrics in error_data.items():
            data_to_save[method] = {
                key: float(value) for key, value in metrics.items()
            }
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(data_to_save, f, indent=2, ensure_ascii=False)
        
        print(f"  ✓ 误差指标已保存: {save_path}")
    
    @staticmethod
    def save_stability_results(stability_results, save_path):
        """保存稳定性测试结果
        
        Args:
            stability_results: 字典 {方法名: [{noise_level, MAE, ...}, ...]}
            save_path: 保存路径（.json文件）
        """
        # 转换为可序列化的格式
        data_to_save = {}
        for method, results in stability_results.items():
            data_to_save[method] = [
                {key: float(value) for key, value in item.items()}
                for item in results
            ]
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(data_to_save, f, indent=2, ensure_ascii=False)
        
        print(f"  ✓ 稳定性结果已保存: {save_path}")
    
    @staticmethod
    def save_n_variation_results(n_values, errors_by_method, save_path):
        """保存参数变化实验结果
        
        Args:
            n_values: n值列表
            errors_by_method: 字典 {方法名: [error1, error2, ...]}
            save_path: 保存路径（.csv文件）
        """
        lines = []
        
        # 表头
        header = ['n'] + list(errors_by_method.keys())
        lines.append(','.join(header))
        
        # 数据行
        for i, n in enumerate(n_values):
            row = [str(n)]
            for method in errors_by_method.keys():
                error = errors_by_method[method][i]
                if error == float('inf'):
                    row.append('inf')
                else:
                    row.append(f'{error:.10e}')
            lines.append(','.join(row))
        
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        
        print(f"  ✓ 参数变化结果已保存: {save_path}")
    
    @staticmethod
    def save_experiment_config(config, save_path):
        """保存实验配置
        
        Args:
            config: 配置字典
            save_path: 保存路径（.json文件）
        """
        # 转换为可序列化的格式
        config_to_save = {}
        for key, value in config.items():
            if isinstance(value, (int, float, str, bool, list, dict)):
                config_to_save[key] = value
            else:
                config_to_save[key] = str(value)
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(config_to_save, f, indent=2, ensure_ascii=False)
        
        print(f"  ✓ 实验配置已保存: {save_path}")


# 测试代码
if __name__ == "__main__":
    # 测试保存功能
    test_data = {
        'Method1': {'MAE': 0.001, 'RMSE': 0.002},
        'Method2': {'MAE': 0.003, 'RMSE': 0.004}
    }
    
    DataExporter.save_error_metrics(test_data, 'test_errors.json')
    print("测试完成")

