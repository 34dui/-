import os
import shutil
from pathlib import Path


def parse_timestamp_from_filename(filename: str):
    """
    从文件名中提取时间戳（最后一段数字）及前缀部分。
    假设格式: {prefix}__{camera}__{timestamp}.pcd
    返回: (prefix_and_camera, timestamp_int)
    """
    base = Path(filename).stem  # 去掉 .pcd
    parts = base.split('__')
    if len(parts) < 2:
        raise ValueError(f"文件名格式不符合预期: {filename}")

    # 最后一部分应为纯数字时间戳
    timestamp_str = parts[-1]
    if not timestamp_str.isdigit():
        raise ValueError(f"时间戳非纯数字: {timestamp_str} in {filename}")

    # 其余部分拼接回去
    prefix_and_camera = '__'.join(parts[:-1])
    return prefix_and_camera, int(timestamp_str)


def get_sorted_pcd_files(lidar_dir: str):
    """
    扫描目录，返回按时间戳排序的文件信息列表。
    每个元素为: (timestamp, original_path, prefix_and_camera)
    """
    pcd_files = []
    for f in Path(lidar_dir).glob("*.pcd"):
        try:
            prefix, ts = parse_timestamp_from_filename(f.name)
            pcd_files.append((ts, str(f), prefix))
        except ValueError as e:
            print(f"跳过文件 {f.name}: {e}")

    if not pcd_files:
        raise RuntimeError("目录中没有有效的 .pcd 文件")

    # 按时间戳排序
    pcd_files.sort(key=lambda x: x[0])
    return pcd_files


def copy_pcd_content(src_path: str, dst_path: str):
    """直接复制点云文件内容（二进制拷贝）"""
    shutil.copy2(src_path, dst_path)


def generate_shifted_versions(lidar_dir: str, output_dir_next: str, output_dir_prev: str):
    """
    生成两个时间偏移版本的点云文件集。
    lidar_dir: 原始点云目录
    output_dir_next: 存放时间戳改为下一帧的目录
    output_dir_prev: 存放时间戳改为上一帧的目录
    """
    # 创建输出目录
    Path(output_dir_next).mkdir(parents=True, exist_ok=True)
    Path(output_dir_prev).mkdir(parents=True, exist_ok=True)

    # 获取排序后的文件列表
    files = get_sorted_pcd_files(lidar_dir)
    print(f"共找到 {len(files)} 个有效点云文件")

    # 1. 时间戳改为下一个时间戳（第0帧内容 -> 第1帧时间戳，……，第N-2帧内容 -> 第N-1帧时间戳）
    for i in range(len(files) - 1):
        src_ts, src_path, src_prefix = files[i]
        _, _, next_prefix = files[i + 1]  # 下一帧的时间戳及前缀
        next_ts = files[i + 1][0]

        # 构造新文件名
        new_name = f"{src_prefix}__{next_ts}.pcd"
        dst_path = os.path.join(output_dir_next, new_name)

        copy_pcd_content(src_path, dst_path)
        print(f"[NEXT] {Path(src_path).name} -> {new_name}")

    # 2. 时间戳改为上一个时间戳（第1帧内容 -> 第0帧时间戳，……，第N-1帧内容 -> 第N-2帧时间戳）
    for i in range(1, len(files)):
        src_ts, src_path, src_prefix = files[i]
        prev_ts = files[i - 1][0]
        _, _, prev_prefix = files[i - 1]

        new_name = f"{src_prefix}__{prev_ts}.pcd"
        dst_path = os.path.join(output_dir_prev, new_name)

        copy_pcd_content(src_path, dst_path)
        print(f"[PREV] {Path(src_path).name} -> {new_name}")


if __name__ == "__main__":
    # 原始点云目录
    LIDAR_DIR = r"D:\ROS_BAG\bag4_1\lidar"

    # 输出目录（建议放在同级目录下，避免覆盖原始文件）
    OUTPUT_NEXT = os.path.join(Path(LIDAR_DIR).parent, "lidar_next_timestamp")
    OUTPUT_PREV = os.path.join(Path(LIDAR_DIR).parent, "lidar_prev_timestamp")

    generate_shifted_versions(LIDAR_DIR, OUTPUT_NEXT, OUTPUT_PREV)
    print("\n处理完成！")
    print(f"下一帧时间戳版本保存在: {OUTPUT_NEXT}")
    print(f"上一帧时间戳版本保存在: {OUTPUT_PREV}")