#!/usr/bin/env python3
"""
PCD转BIN文件转换器（针对WSL环境）
适用于nuScenes格式的点云数据
"""

import struct
import numpy as np
import os
import glob
from pathlib import Path
import sys
import time
from tqdm import tqdm


class PCDToBinConverterWSL:
    def __init__(self, input_dir, output_dir=None, dimensions=5, verbose=False):
        """
        初始化转换器

        Args:
            input_dir: WSL路径中的输入目录
            output_dir: 输出目录，如果为None则与输入目录相同
            dimensions: 输出维度数（4或5）
            verbose: 是否显示详细日志
        """
        # 将输入路径转换为Path对象
        self.input_dir = Path(input_dir)

        # 设置输出目录
        if output_dir is None:
            self.output_dir = self.input_dir
        else:
            self.output_dir = Path(output_dir)
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self.dimensions = dimensions
        self.verbose = verbose

        # 验证维度设置
        if self.dimensions not in [4, 5]:
            raise ValueError("dimensions must be 4 or 5")

        print(f"初始化转换器:")
        print(f"  输入目录: {self.input_dir}")
        print(f"  输出目录: {self.output_dir}")
        print(f"  输出维度: {self.dimensions}")
        print(f"  详细模式: {self.verbose}")

    def find_pcd_files(self):
        """查找所有PCD文件"""
        print(f"正在搜索PCD文件...")

        # 查找所有.pcd文件（不区分大小写）
        pcd_files = []
        for ext in ['.pcd', '.PCD']:
            pattern = str(self.input_dir / f"*{ext}")
            files = glob.glob(pattern)
            pcd_files.extend([Path(f) for f in files])

        # 去重并排序
        pcd_files = sorted(list(set(pcd_files)))

        print(f"找到 {len(pcd_files)} 个PCD文件")

        if self.verbose and pcd_files:
            print("找到的文件:")
            for i, f in enumerate(pcd_files[:10]):  # 只显示前10个
                print(f"  {i + 1}. {f.name}")
            if len(pcd_files) > 10:
                print(f"  ... 还有 {len(pcd_files) - 10} 个文件")

        return pcd_files

    def convert_single_file(self, pcd_path):
        """转换单个PCD文件"""
        try:
            # 检查文件是否存在
            if not pcd_path.exists():
                print(f"  错误: 文件不存在 - {pcd_path}")
                return False

            # 生成输出文件名（添加.bin后缀）
            bin_filename = f"{pcd_path.name}.bin"
            bin_path = self.output_dir / bin_filename

            if self.verbose:
                print(f"  转换: {pcd_path.name} -> {bin_filename}")

            # 读取PCD文件内容
            with open(pcd_path, 'r') as f:
                lines = f.readlines()

            # 解析头部信息，找到数据开始位置
            data_start = 0
            for i, line in enumerate(lines):
                if line.strip() == "DATA ascii":
                    data_start = i + 1
                    break

            if data_start == 0:
                print(f"  错误: 未找到DATA ascii标记 - {pcd_path.name}")
                return False

            # 使用numpy读取数据，更高效
            try:
                # 读取ASCII数据
                data = np.loadtxt(lines[data_start:], dtype=np.float32)

                if data.size == 0:
                    print(f"  警告: 空数据文件 - {pcd_path.name}")
                    return False

                # 确保数据有正确的列数（至少5列）
                if data.shape[1] < 5:
                    print(f"  警告: 数据只有{data.shape[1]}列，但需要至少5列")
                    # 填充缺失的列
                    new_data = np.zeros((data.shape[0], 5), dtype=np.float32)
                    new_data[:, :data.shape[1]] = data
                    data = new_data

                # 根据需要的维度调整数据
                if self.dimensions == 4:
                    # 只保留前4列：x, y, z, intensity
                    data = data[:, :4]
                elif self.dimensions == 5:
                    # 保留所有5列：x, y, z, intensity, ring
                    data = data[:, :5]

                # 写入二进制文件
                data.tofile(bin_path)

                # 验证文件大小
                expected_size = data.shape[0] * data.shape[1] * 4  # float32 = 4字节
                actual_size = bin_path.stat().st_size

                if expected_size != actual_size:
                    print(f"  警告: 文件大小不匹配: 期望 {expected_size} 字节, 实际 {actual_size} 字节")

                if self.verbose:
                    print(f"  成功: {data.shape[0]} 个点, {data.shape[1]} 维, {actual_size} 字节")

                return True

            except Exception as e:
                print(f"  错误: 处理数据时出错 - {str(e)}")
                return False

        except Exception as e:
            print(f"  错误: 转换文件时出错 - {str(e)}")
            return False

    def batch_convert(self):
        """批量转换所有PCD文件"""
        print(f"\n开始批量转换...")

        # 查找所有PCD文件
        pcd_files = self.find_pcd_files()

        if not pcd_files:
            print("没有找到任何PCD文件")
            return

        # 统计信息
        success_count = 0
        fail_count = 0
        total_points = 0

        # 显示进度条
        for pcd_file in tqdm(pcd_files, desc="转换进度", unit="文件"):
            try:
                if self.convert_single_file(pcd_file):
                    success_count += 1

                    # 尝试获取转换后的点数
                    try:
                        bin_file = self.output_dir / f"{pcd_file.name}.bin"
                        if bin_file.exists():
                            size = bin_file.stat().st_size
                            points = size // (self.dimensions * 4)  # float32 = 4字节
                            total_points += points
                    except:
                        pass
                else:
                    fail_count += 1

            except KeyboardInterrupt:
                print("\n用户中断转换")
                break
            except Exception as e:
                print(f"\n转换 {pcd_file.name} 时出错: {str(e)}")
                fail_count += 1

        # 输出统计信息
        print(f"\n转换完成!")
        print(f"  成功: {success_count} 个文件")
        print(f"  失败: {fail_count} 个文件")
        print(f"  总点数: {total_points:,}")

        if success_count > 0:
            print(f"  输出目录: {self.output_dir}")

        return success_count, fail_count

    def verify_conversion(self, sample_size=3):
        """验证转换结果"""
        print(f"\n验证转换结果...")

        # 查找所有BIN文件
        bin_files = list(self.output_dir.glob("*.bin"))

        if not bin_files:
            print("没有找到BIN文件")
            return

        # 随机选择几个文件进行验证
        import random
        sample_files = random.sample(bin_files, min(sample_size, len(bin_files)))

        for bin_file in sample_files:
            try:
                # 读取二进制文件
                data = np.fromfile(bin_file, dtype=np.float32)

                # 重塑为N×dimensions的数组
                if len(data) % self.dimensions != 0:
                    print(f"  警告: {bin_file.name} - 文件大小不匹配!")
                    continue

                data = data.reshape(-1, self.dimensions)

                print(f"  {bin_file.name}:")
                print(f"    点数: {data.shape[0]:,}")
                print(f"    维度: {data.shape[1]}")
                print(f"    大小: {bin_file.stat().st_size:,} 字节")

                # 显示前几个点
                if self.verbose and data.shape[0] > 0:
                    print("    前3个点:")
                    for i in range(min(3, data.shape[0])):
                        point_str = f"      [{data[i, 0]:.3f}, {data[i, 1]:.3f}, {data[i, 2]:.3f}"
                        if self.dimensions >= 4:
                            point_str += f", {data[i, 3]:.1f}"
                        if self.dimensions == 5:
                            point_str += f", {int(data[i, 4])}"
                        point_str += "]"
                        print(point_str)

            except Exception as e:
                print(f"  验证 {bin_file.name} 时出错: {str(e)}")


def main():
    """主函数"""
    print("=" * 60)
    print("PCD转BIN文件转换器 (WSL环境)")
    print("=" * 60)

    # 在WSL中，Windows的D盘挂载在/mnt/d/
    # 您的文件路径: D:\ROS_BAG\win\LIDAR_TOP
    # 对应的WSL路径: /mnt/d/ROS_BAG/win/LIDAR_TOP

    # 设置路径
    wsl_input_path = "/mnt/d/ROS_BAG/nuscenes_v2-all/outp3567/samples/LIDAR_TOP"

    # 创建输出目录（在输入目录下创建bin_files子目录）
    output_path = os.path.join(wsl_input_path, "bin_files")
    print(f"路径: {wsl_input_path}")
    # 检查输入目录是否存在
    if not os.path.exists(wsl_input_path):
        print(f"错误: 输入目录不存在 - {wsl_input_path}")
        print("请检查:")
        print("  1. 是否在WSL环境中运行")
        print("  2. Windows D盘是否正确挂载到/mnt/d/")
        print("  3. 路径是否正确: D:\\ROS_BAG\\win\\LIDAR_TOP")
        sys.exit(1)

    # 用户选择维度
    print("\n请选择输出维度:")
    print("  1. 5维 (x, y, z, intensity, ring) - 完整数据")
    print("  2. 4维 (x, y, z, intensity) - nuScenes标准格式")

    choice = input("请输入选择 (1或2, 默认为1): ").strip()
    if choice == "2":
        dimensions = 4
        print("选择: 4维输出 (nuScenes标准格式)")
    else:
        dimensions = 5
        print("选择: 5维输出 (完整数据)")

    # 创建转换器
    converter = PCDToBinConverterWSL(
        input_dir=wsl_input_path,
        output_dir=output_path,
        dimensions=dimensions,
        verbose=True  # 显示详细日志
    )

    # 批量转换
    success, fail = converter.batch_convert()

    # 验证结果
    if success > 0:
        converter.verify_conversion(sample_size=2)

        # 显示使用说明
        print("\n" + "=" * 60)
        print("使用说明:")
        print(f"  1. 所有BIN文件已保存到: {output_path}")
        print(f"  2. 每个BIN文件包含 {dimensions} 维数据")

        if dimensions == 4:
            print(f"  3. 数据格式: x, y, z, intensity (float32)")
        else:
            print(f"  3. 数据格式: x, y, z, intensity, ring (float32)")

        print(f"  4. 总文件数: {success} 个")

        # 如果要在Windows中访问这些文件
        windows_path = "D:\\ROS_BAG\\win\\LIDAR_TOP\\bin_files"
        print(f"\n在Windows中访问路径:")
        print(f"  {windows_path}")

    print("\n转换完成!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
        sys.exit(0)
    except Exception as e:
        print(f"\n程序运行出错: {str(e)}")
        import traceback

        traceback.print_exc()
        sys.exit(1)