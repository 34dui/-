import os
import sys
flag =1
def extract_timestamp(filename):
    """
    从文件名中提取时间戳部分。
    文件名格式示例：n001-2026-02-01-03-13-46-0800__CAM_BACK__1769915627117393.jpg
    返回：时间戳字符串（如 '1769915627117393'）
    """
    # 按 '__' 分割，取最后一部分（包含扩展名）
    parts = filename.split('__')
    if len(parts) < 3:
        raise ValueError(f"文件名格式异常: {filename}")
    timestamp_with_ext = parts[-1]  # 如 '1769915627117393.jpg'
    timestamp, _ = os.path.splitext(timestamp_with_ext)
    return timestamp

def get_cam_back_mapping(cam_back_path):
    """
    遍历 CAM_BACK 目录，返回一个字典：{时间戳: 主文件名（不含扩展名）}
    """
    global flag
    mapping = {}
    for fname in os.listdir(cam_back_path):
        full_path = os.path.join(cam_back_path, fname)
        if not os.path.isfile(full_path):
            continue
        try:
            ts = extract_timestamp(fname)
        except ValueError as e:
            print(f"  跳过无法解析的文件: {fname} ({e})")
            flag = 0
            continue
        # 主文件名不含扩展名（即去掉最后的 .xxx）
        basename_without_ext = os.path.splitext(fname)[0]
        if ts in mapping:
            print(f"  警告：时间戳 {ts} 在 CAM_BACK 中出现多次，使用最后出现的文件 {fname}")
            flag = 0
        mapping[ts] = basename_without_ext
    return mapping

def rename_sensor_dir(sensor_path, cam_back_mapping, sensor_name):
    """
    将 sensor_path 下的所有文件根据 cam_back_mapping 重命名。
    """
    global flag
    if not os.path.isdir(sensor_path):
        print(f"  警告：目录不存在 {sensor_path}")
        flag = 0
        return

    files = [f for f in os.listdir(sensor_path) if os.path.isfile(os.path.join(sensor_path, f))]
    if not files:
        print(f"  目录为空: {sensor_path}")
        flag = 0
        return

    print(f"  处理 {sensor_name} ...")
    renamed_count = 0
    for fname in files:
        old_path = os.path.join(sensor_path, fname)
        try:
            ts = extract_timestamp(fname)
        except ValueError as e:
            print(f"    跳过无法解析的文件: {fname} ({e})")
            flag = 0
            continue

        if ts not in cam_back_mapping:
            print(f"    警告：时间戳 {ts} 在 CAM_BACK 中不存在，文件 {fname} 将被跳过")
            flag = 0
            continue

        # 新文件名：CAM_BACK 主文件名 + 原始扩展名
        new_basename = cam_back_mapping[ts] + os.path.splitext(fname)[1]
        new_path = os.path.join(sensor_path, new_basename)

        # 如果新旧文件名相同，跳过
        if fname == new_basename:
            continue

        # 处理目标文件已存在的情况（几乎不会发生，但为安全）
        if os.path.exists(new_path):
            base, ext = os.path.splitext(new_basename)
            counter = 1
            while os.path.exists(os.path.join(sensor_path, f"{base}_{counter}{ext}")):
                counter += 1
            new_path = os.path.join(sensor_path, f"{base}_{counter}{ext}")
            print(f"    目标文件已存在，重命名为: {os.path.basename(new_path)}")

        os.rename(old_path, new_path)
        print(f"    {fname} -> {os.path.basename(new_path)}")
        renamed_count += 1

    print(f"  {sensor_name} 处理完成，重命名 {renamed_count} 个文件")

def main():
    global flag
    root = r"D:\ROS_BAG\nuscenes_v2-all\outp7-2"
    top_dirs = ['samples']
    cam_back = 'CAM_BACK'
    other_sensors = ['CAM_FRONT', 'CAM_LEFT', 'CAM_RIGHT', 'LIDAR_TOP']
    flag = 1

    print("即将执行重命名操作，请确认：")
    print(f"根目录: {root}")
    print(f"顶级目录: {top_dirs}")
    print(f"将根据 {cam_back} 中的文件名，将 {other_sensors} 中的文件重命名为相同主文件名（保留各自扩展名）")
    confirm = input("是否继续？(y/n): ")
    if confirm.lower() != 'y':
        print("已取消")
        sys.exit(0)

    for top in top_dirs:
        top_path = os.path.join(root, top)
        if not os.path.isdir(top_path):
            print(f"警告：顶级目录不存在 {top_path}，跳过")
            continue

        cam_back_path = os.path.join(top_path, cam_back)
        if not os.path.isdir(cam_back_path):
            print(f"警告：{cam_back} 目录不存在 {cam_back_path}，跳过 {top}")
            continue

        print(f"\n处理顶级目录: {top}")
        # 构建 CAM_BACK 时间戳映射
        cam_back_mapping = get_cam_back_mapping(cam_back_path)
        if not cam_back_mapping:
            print(f"  CAM_BACK 中没有有效文件，跳过 {top}")
            continue
        print(f"  CAM_BACK 有效时间戳数量: {len(cam_back_mapping)}")

        # 处理其他传感器
        for sensor in other_sensors:
            sensor_path = os.path.join(top_path, sensor)
            rename_sensor_dir(sensor_path, cam_back_mapping, sensor)
    if flag ==0:
        print("\n存在问题")
    print("\n所有操作完成！")

if __name__ == "__main__":
    main()