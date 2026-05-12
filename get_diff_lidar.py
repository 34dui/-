import os
import shutil

# ========== 路径配置 ==========
lidar_dir = r"E:\merged_dataset\sweeps\LIDAR_TOP"
cam_dirs = {
    "CAM_FRONT": r"E:\merged_dataset\sweeps\CAM_FRONT",
    "CAM_BACK":  r"E:\merged_dataset\sweeps\CAM_BACK",
    "CAM_LEFT":  r"E:\merged_dataset\sweeps\CAM_LEFT",
    "CAM_RIGHT": r"E:\merged_dataset\sweeps\CAM_RIGHT",
}
search_root = r"D:\ROS_BAG\nuscenes_v2-all\aa1.5-adjust\sweeps"   # 用来寻找缺失图片的目录

# 时间戳容差（微秒）
TOLERANCE_US = 2


def parse_filename(fname):
    """
    从文件名提取 (序列ID, 时间戳, 相机名)
    例如 'n001-...__CAM_BACK__1773281057270209.jpg'
        -> ('n001-...', 1773281057270209, 'CAM_BACK')
    无法解析则返回 (None, None, None)
    """
    try:
        parts = fname.split('__')
        if len(parts) < 3:
            return None, None, None
        seq_id = parts[0]
        cam_name = parts[1]          # 第二个下划线分割的部分是相机名
        timestamp_str = parts[-1].split('.')[0]  # 去掉所有扩展名，取纯数字
        timestamp = int(timestamp_str)
        return seq_id, timestamp, cam_name
    except:
        return None, None, None


# ========== 1. 加载所有点云 ==========
print("=" * 60)
print("加载点云...")
lidar_files = [f for f in os.listdir(lidar_dir) if os.path.isfile(os.path.join(lidar_dir, f))]
lidar_records = []          # (seq_id, ts)
lidar_parse_fails = []

for f in lidar_files:
    seq_id, ts, _ = parse_filename(f)
    if seq_id is None or ts is None:
        lidar_parse_fails.append(f)
    else:
        lidar_records.append((seq_id, ts))

print(f"成功解析点云: {len(lidar_records)} 个")
if lidar_parse_fails:
    print(f"解析失败的点云 ({len(lidar_parse_fails)} 个):")
    for f in lidar_parse_fails:
        print(f"  {f}")

# ========== 2. 收集现有相机图片 ==========
print("\n收集现有相机图片...")
existing_image_set = set()   # 存储 (seq_id, ts) 表示该帧已有某个相机图片

for cam_name, cam_path in cam_dirs.items():
    if not os.path.isdir(cam_path):
        print(f"[警告] 目录不存在: {cam_path}")
        continue
    for f in os.listdir(cam_path):
        full = os.path.join(cam_path, f)
        if os.path.isfile(full):
            seq_id, ts, _ = parse_filename(f)
            if seq_id and ts is not None:
                existing_image_set.add((seq_id, ts))

print(f"现有图片帧数（去重后）: {len(existing_image_set)}")

# ========== 3. 找出多余点云（无任何现有相机图片匹配） ==========
print("\n查找多余点云...")
extra_lidar = []   # 存储 (seq_id, ts, 文件名)

for f in lidar_files:
    if f in lidar_parse_fails:
        continue
    seq_id, ts, _ = parse_filename(f)
    # 检查是否存在图片匹配（任何相机）
    found = any(
        seq_id == img_seq and abs(ts - img_ts) <= TOLERANCE_US
        for img_seq, img_ts in existing_image_set
    )
    if not found:
        extra_lidar.append((seq_id, ts, f))

print(f"多余点云（无图片匹配）: {len(extra_lidar)} 个")
if not extra_lidar:
    print("✅ 点云与图片已对齐，无需补全。")
    exit(0)

# ========== 4. 在搜索目录中寻找匹配的图片 ==========
print(f"\n在以下路径递归搜索缺失图片: {search_root}")
if not os.path.isdir(search_root):
    print(f"❌ 搜索目录不存在！请检查路径。")
    exit(1)

found_matches = []   # 元素: (源文件完整路径, 目标相机名, 目标文件名)

# 遍历搜索目录下所有文件
for root, dirs, files in os.walk(search_root):
    for f in files:
        full_path = os.path.join(root, f)
        seq_id, ts, cam_name = parse_filename(f)
        if seq_id is None or ts is None or cam_name is None:
            continue

        # 检查这个图片是否匹配某个多余点云
        for lidar_seq, lidar_ts, lidar_fname in extra_lidar:
            if seq_id == lidar_seq and abs(ts - lidar_ts) <= TOLERANCE_US:
                # 确认目标相机文件夹存在
                if cam_name in cam_dirs:
                    found_matches.append((full_path, cam_name, f))
                else:
                    print(f"  跳过非目标相机文件: {f} (相机 {cam_name} 不在目标列表)")
                break   # 一张图片只匹配一个点云（通常不会一图多匹配）

print(f"找到可补全的图片: {len(found_matches)} 个")

# ========== 5. 显示结果 ==========
if not found_matches:
    print("❌ 在搜索目录中未找到任何匹配图片。")
    exit(0)

print("\n以下图片将复制到对应的相机文件夹：")
for src, cam, dst_name in found_matches:
    dst_dir = cam_dirs[cam]
    print(f"  {src}  ->  {dst_dir}\\{dst_name}")

# ========== 6. 人工确认并执行复制 ==========
while True:
    answer = input("\n是否确认复制以上文件？(y/n): ").strip().lower()
    if answer in ('y', 'yes'):
        copied_count = 0
        for src, cam, dst_name in found_matches:
            dst_dir = cam_dirs[cam]
            os.makedirs(dst_dir, exist_ok=True)
            dst_path = os.path.join(dst_dir, dst_name)
            if os.path.exists(dst_path):
                print(f"  [跳过] 目标已存在: {dst_path}")
                continue
            shutil.copy2(src, dst_path)   # 复制并保留元数据
            print(f"  复制: {src} -> {dst_path}")
            copied_count += 1
        print(f"✅ 完成，成功复制 {copied_count} 个文件（已存在被跳过）。")
        break
    elif answer in ('n', 'no'):
        print("❌ 已取消，未复制任何文件。")
        break
    else:
        print("无效输入，请输入 y 或 n。")