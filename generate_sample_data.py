#!/usr/bin/env python3
import os
import json
import re
import hashlib
from collections import defaultdict

def parse_file_info(filename, sensor_type_from_path):
    """
    从文件名提取时间戳（微秒）和传感器类型。
    文件名格式：n001-2026-02-01-03-13-46-0800__CAM_BACK__1769915627117393.jpg
    返回 (timestamp, sensor_type) 或 (None, None)
    """
    match = re.search(r'__(\d+)\.(jpg|pcd)$', filename)
    if match:
        timestamp = int(match.group(1))
        return timestamp, sensor_type_from_path
    return None, None

def generate_token(seed):
    """生成 MD5 哈希作为 token"""
    return hashlib.md5(str(seed).encode()).hexdigest()

def build_sensor_channel_map(sensor_json_path, calibrated_sensor_json_path):
    """
    从 sensor.json 和 calibrated_sensor.json 构建从传感器通道名到 calibrated_sensor_token 的映射。
    """
    with open(sensor_json_path, 'r') as f:
        sensors = json.load(f)
    # sensor 条目: { "token": "...", "channel": "CAM_FRONT", ... }
    sensor_token_to_channel = {s['token']: s['channel'] for s in sensors if 'channel' in s}

    with open(calibrated_sensor_json_path, 'r') as f:
        calib_sensors = json.load(f)
    # calibrated_sensor 条目: { "token": "...", "sensor_token": "...", ... }
    channel_to_calib_token = {}
    for calib in calib_sensors:
        sensor_token = calib.get('sensor_token')
        if sensor_token in sensor_token_to_channel:
            channel = sensor_token_to_channel[sensor_token]
            channel_to_calib_token[channel] = calib['token']
    return channel_to_calib_token

def main():
    base_path = "/mnt/d/ROS_BAG"
    v1_mini_path = os.path.join(base_path, "nuscenes_v2-all", "v1.0-mini")
    sample_json_path = os.path.join(v1_mini_path, "sample.json")
    ego_pose_json_path = os.path.join(v1_mini_path, "ego_pose.json")
    sensor_json_path = os.path.join(v1_mini_path, "sensor.json")
    calibrated_sensor_json_path = os.path.join(v1_mini_path, "calibrated_sensor.json")
    output_sample_data_json = os.path.join(v1_mini_path, "sample_data.json")

    # 读取 sample.json，建立 timestamp -> sample_token 映射（仅关键帧）
    with open(sample_json_path, 'r') as f:
        samples = json.load(f)
    timestamp_to_sample_token = {s['timestamp']: s['token'] for s in samples}
    keyframe_timestamps = set(timestamp_to_sample_token.keys())
    print(f"Total keyframes from sample.json: {len(keyframe_timestamps)}")

    # 读取 ego_pose.json，建立 timestamp -> ego_pose_token 映射
    with open(ego_pose_json_path, 'r') as f:
        ego_poses = json.load(f)
    timestamp_to_ego_pose_token = {ep['timestamp']: ep['token'] for ep in ego_poses}

    # 构建传感器通道到 calibrated_sensor_token 的映射
    channel_to_calib_token = build_sensor_channel_map(sensor_json_path, calibrated_sensor_json_path)
    print("Channel to calibrated_sensor_token mapping:")
    for ch, tok in channel_to_calib_token.items():
        print(f"  {ch}: {tok}")

    # 定义两个数据目录
    data_dirs = [
        os.path.join(base_path, "nuscenes_v2-all", "samples")
    ]

    # 收集所有文件信息，按传感器类型分组
    files_by_channel = defaultdict(list)   # channel -> list of (timestamp, full_path, filename)

    for data_dir in data_dirs:
        if not os.path.exists(data_dir):
            print(f"Warning: {data_dir} does not exist, skipping.")
            continue
        for root, _, files in os.walk(data_dir):
            # 传感器类型取自目录名（如 CAM_BACK）
            sensor_type = os.path.basename(root)
            if sensor_type not in ['CAM_BACK', 'CAM_FRONT', 'CAM_LEFT', 'CAM_RIGHT', 'LIDAR_TOP']:
                #print(sensor_type)
                continue
            for f in files:
                timestamp, _ = parse_file_info(f, sensor_type)
                if timestamp is not None:
                    files_by_channel[sensor_type].append((timestamp, os.path.join(root, f), f))

    # 对每个通道内的文件按时间戳排序
    for ch in files_by_channel:
        files_by_channel[ch].sort(key=lambda x: x[0])

    # 生成 sample_data 条目（仅针对关键帧时间戳）
    sample_data_list = []
    for channel, file_list in files_by_channel.items():
        calib_token = channel_to_calib_token.get(channel)
        if not calib_token:
            print(f"Warning: No calibrated_sensor_token found for channel {channel}, skipping {len(file_list)} files.")
            continue

        # 是否为点云
        is_lidar = (channel == 'LIDAR_TOP')

        for timestamp, full_path, orig_filename in file_list:
            # 仅处理关键帧时间戳
            if timestamp not in keyframe_timestamps:
                continue

            sample_token = timestamp_to_sample_token.get(timestamp)
            ego_pose_token = timestamp_to_ego_pose_token.get(timestamp)
            if not sample_token:
                print(f"Warning: No sample found for timestamp {timestamp} in {channel}, skipping file {orig_filename}")
                continue
            if not ego_pose_token:
                print(f"Warning: No ego_pose found for timestamp {timestamp} in {channel}, skipping file {orig_filename}")
                continue

            # 生成 sample_data token
            token = generate_token(f"{timestamp}_{channel}")

            # 确定文件格式和文件名（JSON 中的路径相对于数据集根目录）
            if is_lidar:
                # 点云：将原 .pcd 后缀改为 .pcd.bin
                base_name = orig_filename[:-4]  # 去掉 .pcd
                json_filename = f"samples/{channel}/{base_name}.pcd.bin"
                fileformat = "pcd.bin"
                height = None
                width = None
            else:
                # 相机
                json_filename = f"samples/{channel}/{orig_filename}"
                fileformat = "jpg"
                # 假设所有图片尺寸为 1920x1080
                height = 1080
                width = 1920

            # 构建条目（暂不包含 prev/next）
            entry = {
                "token": token,
                "sample_token": sample_token,
                "ego_pose_token": ego_pose_token,
                "calibrated_sensor_token": calib_token,
                "timestamp": timestamp,
                "fileformat": fileformat,
                "is_key_frame": True,
                "filename": json_filename
            }
            if not is_lidar:
                entry["height"] = height
                entry["width"] = width

            sample_data_list.append(entry)

    # 建立 calibrated_sensor_token 到通道的反向映射
    calib_to_channel = {v: k for k, v in channel_to_calib_token.items()}

    # 按通道分组
    channel_entries = defaultdict(list)
    for entry in sample_data_list:
        calib_tok = entry['calibrated_sensor_token']
        channel = calib_to_channel.get(calib_tok)
        if channel:
            channel_entries[channel].append(entry)
        else:
            print(f"Warning: Cannot determine channel for calib token {calib_tok}")

    # 对每个通道内的条目按时间戳排序，设置 prev/next
    all_entries = []
    for channel, entries in channel_entries.items():
        entries.sort(key=lambda x: x['timestamp'])
        for i, entry in enumerate(entries):
            entry['prev'] = entries[i-1]['token'] if i > 0 else ""
            entry['next'] = entries[i+1]['token'] if i < len(entries)-1 else ""
            all_entries.append(entry)

    # 全局按时间戳排序输出（便于检查）
    all_entries.sort(key=lambda x: x['timestamp'])

    # 写入 sample_data.json
    os.makedirs(os.path.dirname(output_sample_data_json), exist_ok=True)
    with open(output_sample_data_json, 'w') as f:
        json.dump(all_entries, f, indent=2)

    print(f"\nDone! Generated {len(all_entries)} sample_data entries.")
    print(f"Expected (keyframes * 5): {len(keyframe_timestamps) * 5}")
    if len(all_entries) != len(keyframe_timestamps) * 5:
        print("Warning: Number of entries does not match expected. Check warnings above.")
    print(f"Sample data saved to: {output_sample_data_json}")

if __name__ == "__main__":
    main()