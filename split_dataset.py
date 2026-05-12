import shutil
from pathlib import Path

# ====== 配置路径 ======
src_root = Path(r"D:\ROS_BAG\nuscenes-v2-2\samples")  # 原始数据集根目录（包含传感器子文件夹）
dst_root = Path(r"D:\ROS_BAG\nuscenes-v2-2-split")  # 输出根目录

# 传感器子文件夹列表
sensor_dirs = ["CAM_BACK", "CAM_FRONT", "CAM_LEFT", "CAM_RIGHT", "LIDAR_TOP"]

# 分割数量
split_count = 106  # 每个子集应有106组样本


# ====== 创建目标文件夹结构 ======
def create_dst_dirs():
    for part in ["samples1", "samples2"]:
        for sensor in sensor_dirs:
            (dst_root / part / sensor).mkdir(parents=True, exist_ok=True)


# ====== 复制文件并验证 ======
def copy_and_verify():
    # 先创建目标文件夹
    create_dst_dirs()

    # 存储验证信息
    verification_results = {}

    # 对每个传感器文件夹进行处理
    for sensor in sensor_dirs:
        src_sensor_path = src_root / sensor
        # 获取所有文件，并按文件名排序（与文件管理器默认排序一致）
        files = sorted(src_sensor_path.glob("*"))
        total_files = len(files)
        print(f"\n{sensor}: 共 {total_files} 个文件")

        if total_files != 212:
            print(f"警告: {sensor} 中的文件数量为 {total_files}，预期为 212，请检查！")
            # 数量不一致时，仍尝试分割，但可能影响对应关系
            # 此处继续处理，但会在验证时发现不一致
        else:
            print("文件数量符合预期 212。")

        # 分割文件列表
        files_part1 = files[:split_count]  # 前106个
        files_part2 = files[split_count:]  # 后106个

        # 记录原始前106个文件名（用于验证）
        original_names_part1 = [f.name for f in files_part1]

        # 复制到 samples1
        for f in files_part1:
            dst_file = dst_root / "samples1" / sensor / f.name
            shutil.copy2(f, dst_file)
            print(f"已复制: {f.name} -> samples1/{sensor}/")

        # 复制到 samples2
        for f in files_part2:
            dst_file = dst_root / "samples2" / sensor / f.name
            shutil.copy2(f, dst_file)
            print(f"已复制: {f.name} -> samples2/{sensor}/")

        # 验证 samples1 中的文件是否与原始前106个一致
        target_sensor_path = dst_root / "samples1" / sensor
        target_files = sorted(target_sensor_path.glob("*"))
        target_names = [f.name for f in target_files]

        # 比较
        if target_names == original_names_part1:
            verification_results[sensor] = "一致"
            print(f"验证: {sensor} 在 samples1 中的文件与原始前106个完全一致。")
        else:
            verification_results[sensor] = "不一致"
            print(f"验证: {sensor} 在 samples1 中的文件与原始前106个不一致！")
            # 打印差异
            set_original = set(original_names_part1)
            set_target = set(target_names)
            missing = set_original - set_target
            extra = set_target - set_original
            if missing:
                print(f"  原始前106个中存在但目标中缺失: {missing}")
            if extra:
                print(f"  目标中存在但原始前106个中缺失: {extra}")

    # 总结验证结果
    print("\n========== 验证结果汇总 ==========")
    all_consistent = True
    for sensor, result in verification_results.items():
        print(f"  {sensor}: {result}")
        if result != "一致":
            all_consistent = False
    if all_consistent:
        print("所有传感器验证通过，顺序完全正确！")
    else:
        print("部分传感器验证失败，请检查日志。")
    print("===================================")


# ====== 主程序 ======
if __name__ == "__main__":
    copy_and_verify()