import os
import shutil

# 路径配置
lidar_dir = r"E:\merged_dataset\sweeps\LIDAR_TOP"
cam_dirs = {
    "CAM_FRONT": r"E:\merged_dataset\sweeps\CAM_FRONT",
    "CAM_BACK":  r"E:\merged_dataset\sweeps\CAM_BACK",
    "CAM_LEFT":  r"E:\merged_dataset\sweeps\CAM_LEFT",
    "CAM_RIGHT": r"E:\merged_dataset\sweeps\CAM_RIGHT",
}
duo_root = r"E:\merged_dataset\sweeps\duo"

# 时间戳匹配容差（微秒）
TOLERANCE_US = 2


def parse_filename(fname):
    """
    从文件名提取 (序列ID, 时间戳)
    例如: 'n001-2026-03-12-02-04-17-0800__LIDAR_TOP__1773281057270209.pcd.bin'
    -> ('n001-2026-03-12-02-04-17-0800', 1773281057270209)
    """
    try:
        parts = fname.split('__')
        if len(parts) < 3:
            return None, None
        seq_id = parts[0]
        # 最后一部分去掉所有扩展名，取纯数字时间戳
        timestamp_str = parts[-1].split('.')[0]
        timestamp = int(timestamp_str)
        return seq_id, timestamp
    except:
        return None, None


# ==================== 第一阶段：扫描差异 ====================

print("=" * 60)
print("正在扫描点云数据...")

# 加载点云
lidar_files = [f for f in os.listdir(lidar_dir) if os.path.isfile(os.path.join(lidar_dir, f))]
print(f"LIDAR_TOP 目录文件总数: {len(lidar_files)}")

lidar_records = []      # (seq_id, timestamp)
lidar_parse_fails = []

for f in lidar_files:
    seq_id, ts = parse_filename(f)
    if seq_id is None or ts is None:
        lidar_parse_fails.append(f)
    else:
        lidar_records.append((seq_id, ts))

print(f"成功解析点云: {len(lidar_records)} 个")
if lidar_parse_fails:
    print(f"解析失败的点云文件 ({len(lidar_parse_fails)} 个):")
    for f in lidar_parse_fails:
        print(f"  - {f}")

print("\n正在分析各相机文件夹...")
# 收集所有待移动文件的信息
to_move = {}   # {cam_name: [filenames]}

for cam_name, cam_path in cam_dirs.items():
    if not os.path.isdir(cam_path):
        print(f"[警告] 目录不存在: {cam_path}")
        continue

    cam_files = [f for f in os.listdir(cam_path) if os.path.isfile(os.path.join(cam_path, f))]
    move_list = []

    for f in cam_files:
        seq_id, ts = parse_filename(f)
        if seq_id is None or ts is None:
            move_list.append(f)
            continue

        # 在点云记录中寻找序列ID相同且时间戳差≤2微秒的匹配
        matched = any(
            seq_id == lidar_seq and abs(ts - lidar_ts) <= TOLERANCE_US
            for lidar_seq, lidar_ts in lidar_records
        )
        if not matched:
            move_list.append(f)

    keep_count = len(cam_files) - len(move_list)
    print(f"\n{cam_name}: 总数 {len(cam_files)}, 保留 {keep_count}, 将移动 {len(move_list)}")

    if move_list:
        to_move[cam_name] = move_list


# ==================== 显示差异详细列表 ====================

if not to_move:
    print("\n✅ 所有图片都与点云匹配，无需移动任何文件。")
    exit(0)

print("\n" + "=" * 60)
print("以下是需要移动到 duo 目录的文件列表：")
for cam_name, files in to_move.items():
    print(f"\n[{cam_name}] 共 {len(files)} 个文件：")
    for f in files:
        print(f"  - {f}")

print("\n目标路径: E:\\merged_dataset\\sweeps\\duo\\<相机名>\\")


# ==================== 第二阶段：人工确认 ====================

while True:
    answer = input("\n是否确认移动以上文件？(输入 y 确认，n 取消): ").strip().lower()
    if answer in ('y', 'yes'):
        print("\n开始移动文件...")
        for cam_name, files in to_move.items():
            dst_dir = os.path.join(duo_root, cam_name)
            os.makedirs(dst_dir, exist_ok=True)
            for f in files:
                src = os.path.join(cam_dirs[cam_name], f)
                dst = os.path.join(dst_dir, f)
                shutil.move(src, dst)
                # 如需查看移动详情可取消下一行注释
                # print(f"  移动: {src} -> {dst}")
        print("✅ 移动完成。")
        break
    elif answer in ('n', 'no'):
        print("❌ 已取消，未移动任何文件。")
        break
    else:
        print("无效输入，请输入 y 或 n。")