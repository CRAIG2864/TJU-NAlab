#!/bin/bash
# 清空实验结果脚本 (Linux/Mac)

echo "================================"
echo "清空实验结果"
echo "================================"
echo ""

# 检查 results 目录是否存在
if [ ! -d "results" ]; then
    echo "results 目录不存在，无需清理"
    exit 0
fi

# 统计文件数
file_count=$(find results -type f | wc -l)

if [ $file_count -eq 0 ]; then
    echo "results 目录已经是空的"
    exit 0
fi

echo "发现 $file_count 个文件"
echo ""

# 询问确认
read -p "确定要删除所有实验结果吗？(y/N): " confirm

if [ "$confirm" != "y" ] && [ "$confirm" != "Y" ]; then
    echo "已取消"
    exit 0
fi

echo ""
echo "正在清理..."

# 删除所有文件但保留目录结构
find results -type f -delete

echo "✓ 已删除所有结果文件"

# 重新创建空的子目录
mkdir -p results/figures
mkdir -p results/data

echo "✓ 目录结构已重置"
echo ""
echo "清理完成！"
echo ""
echo "目录结构:"
tree results/ 2>/dev/null || find results -type d
echo ""

