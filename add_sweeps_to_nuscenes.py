#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import re
import uuid
import bisect
import numpy as np
import rosbag
import pyproj
from PIL import Image
from tqdm import tqdm
from collections import defaultdict

# ---------- 硬编码路径 ----------
DATASET_ROOT = "/mnt/d/ROS_BAG/nuscenes_v2-all"          # 数据集根目录
BAG_DIR = "/mnt/d/ROS_BAG"                               # bag文件所在目录
BAG_FILES = ["outp7-2.bag"]               # bag文件名列表

# 后轴中心到天线相位中心的偏移（车辆坐标系：x前，y左，z上）
OFFSET_ANTENNA_VEHICLE = np.array([0.70, -0.22, 1.53])   # 单位：米

VALID_SENSORS = {'CAM_FRONT', 'CAM_BACK', 'CAM_LEFT', 'CAM_RIGHT', 'LIDAR_TOP'}

def parse_filename(filename):
    base = os.path.basename(filename)
    match = re.search(r'__(\d+)\.(?:jpg|pcd|bin|pcd\.bin)$', base)
    if match:
        timestamp_us = int(match.group(1))
        parts = base.split('__')
        if len(parts) >= 3:
            sensor = parts[-2]
            return sensor, timestamp_us
    return None, None

def quat_to_rot(q):
    w, x, y, z = q
    R = np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z),     2*(y*z - w*x)],
        [2*(x*z - w*y),         2*(y*z + w*x), 1 - 2*(x*x + y*y)]
    ])
    return R

def get_utm_zone(lon):
    return int((lon + 180) / 6) + 1

def load_bag_data(bag_path):
    gps_dict = {}
    imu_dict = {}
    with rosbag.Bag(bag_path, 'r') as bag:
        for topic, msg, t in bag.read_messages(topics=['/sync/rtk_fix', '/sync/rtk_imu']):
            ts = msg.header.stamp.secs * 1_000_000 + msg.header.stamp.nsecs // 1000
            if topic == '/sync/rtk_fix':
                gps_dict[ts] = (msg.latitude, msg.longitude, msg.altitude)
            elif topic == '/sync/rtk_imu':
                imu_dict[ts] = (msg.orientation.x, msg.orientation.y,
                                msg.orientation.z, msg.orientation.w)
    return gps_dict, imu_dict

def get_image_size(image_path):
    with Image.open(image_path) as img:
        return img.width, img.height

def build_sensor_calib_map(sample_data_list):
    sensor_map = {}
    for sd in sample_data_list:
        fname = sd['filename']
        parts = fname.split('/')
        if len(parts) >= 2:
            sensor = parts[-2]
            if sensor not in sensor_map:
                sensor_map[sensor] = sd['calibrated_sensor_token']
    return sensor_map

def main():
    v1_mini = os.path.join(DATASET_ROOT, 'v1.0-mini')
    ego_pose_path = os.path.join(v1_mini, 'ego_pose.json')
    sample_data_path = os.path.join(v1_mini, 'sample_data.json')
    sample_path = os.path.join(v1_mini, 'sample.json')
    sweeps_dir = os.path.join(DATASET_ROOT, 'sweeps')

    # 加载现有JSON
    with open(ego_pose_path, 'r') as f:
        ego_pose_list = json.load(f)
    with open(sample_data_path, 'r') as f:
        sample_data_list = json.load(f)
    with open(sample_path, 'r') as f:
        samples = json.load(f)

    # 关键帧时间戳列表（升序）
    keyframe_timestamps = sorted([s['timestamp'] for s in samples])
    timestamp_to_sample_token = {s['timestamp']: s['token'] for s in samples}
    print(f"Loaded {len(keyframe_timestamps)} keyframes from sample.json")

    # 传感器校准映射
    sensor_calib_map = build_sensor_calib_map(sample_data_list)
    print("Sensor to calibrated_sensor_token mapping:")
    for sensor, token in sensor_calib_map.items():
        print(f"  {sensor}: {token}")

    # 加载bag数据
    all_gps = {}
    all_imu = {}
    for bag_file in BAG_FILES:
        bag_path = os.path.join(BAG_DIR, bag_file)
        if not os.path.exists(bag_path):
            print(f"Warning: {bag_path} not found, skipping.")
            continue
        print(f"Loading data from {bag_file} ...")
        gps, imu = load_bag_data(bag_path)
        all_gps.update(gps)
        all_imu.update(imu)

    if not all_gps or not all_imu:
        raise RuntimeError("No GPS/IMU data loaded from bags.")

    print(f"Loaded {len(all_gps)} GPS messages and {len(all_imu)} IMU messages.")

    # 收集sweeps文件，并按时间戳分组（因为同一时间戳可能有多个传感器）
    sweep_files_by_ts = defaultdict(list)  # timestamp_us -> list of (sensor, full_path)
    for sensor in os.listdir(sweeps_dir):
        sensor_path = os.path.join(sweeps_dir, sensor)
        if not os.path.isdir(sensor_path) or sensor not in VALID_SENSORS:
            continue
        for fname in os.listdir(sensor_path):
            full_path = os.path.join(sensor_path, fname)
            if os.path.isfile(full_path):
                parsed_sensor, ts = parse_filename(full_path)
                if parsed_sensor == sensor and ts is not None:
                    sweep_files_by_ts[ts].append((sensor, full_path))
                else:
                    print(f"Warning: cannot parse {full_path}, skipping.")

    print(f"Found {len(sweep_files_by_ts)} unique timestamps with sweeps files.")

    # 准备存储新记录的列表
    new_ego_poses = []
    new_sample_data = []

    gps_timestamps = np.array(sorted(all_gps.keys()))
    imu_timestamps = np.array(sorted(all_imu.keys()))

    utm_transformers = {}

    def get_utm_transformer(lon):
        zone = get_utm_zone(lon)
        if zone not in utm_transformers:
            utm_transformers[zone] = pyproj.Transformer.from_crs(
                {"proj": 'latlong', "datum": 'WGS84'},
                {"proj": 'utm', "zone": zone, "ellps": 'WGS84', "south": False},
                always_xy=True
            )
        return utm_transformers[zone]

    # 处理每个时间戳
    skipped_no_keyframe = 0
    for timestamp_us, file_list in tqdm(sweep_files_by_ts.items(), desc="Processing timestamps"):
        # 分配 sample_token：找时间戳之后的第一个关键帧
        pos = bisect.bisect_right(keyframe_timestamps, timestamp_us)
        if pos == len(keyframe_timestamps):
            # 没有之后的关键帧，跳过该时间戳下的所有文件
            skipped_no_keyframe += len(file_list)
            continue
        sample_ts = keyframe_timestamps[pos]
        sample_token = timestamp_to_sample_token[sample_ts]

        # 匹配GPS/IMU（允许2微秒误差）
        if timestamp_us in all_gps:
            gps_data = all_gps[timestamp_us]
        else:
            idx_gps = np.argmin(np.abs(gps_timestamps - timestamp_us))
            nearest = gps_timestamps[idx_gps]
            if abs(nearest - timestamp_us) <= 2:
                gps_data = all_gps[nearest]
            else:
                print(f"Warning: no GPS within 2us for timestamp {timestamp_us}, skipping {len(file_list)} files.")
                skipped_no_keyframe += len(file_list)
                continue

        if timestamp_us in all_imu:
            imu_data = all_imu[timestamp_us]
        else:
            idx_imu = np.argmin(np.abs(imu_timestamps - timestamp_us))
            nearest = imu_timestamps[idx_imu]
            if abs(nearest - timestamp_us) <= 2:
                imu_data = all_imu[nearest]
            else:
                print(f"Warning: no IMU within 2us for timestamp {timestamp_us}, skipping {len(file_list)} files.")
                skipped_no_keyframe += len(file_list)
                continue

        lat, lon, alt = gps_data
        imu_ros = imu_data
        q_nus = [imu_ros[3], imu_ros[0], imu_ros[1], imu_ros[2]]

        trans = get_utm_transformer(lon)
        easting, northing = trans.transform(lon, lat)

        R = quat_to_rot(q_nus)
        antenna_global = np.array([easting, northing, alt])
        offset_global = R @ OFFSET_ANTENNA_VEHICLE
        ego_global = antenna_global - offset_global

        translation = [float(ego_global[0]), float(ego_global[1]), 0.0]

        # 生成一个 ego_pose token 供该时间戳下的所有传感器共享
        ego_token = uuid.uuid4().hex
        ego_record = {
            "token": ego_token,
            "timestamp": timestamp_us,
            "translation": translation,
            "rotation": [float(q_nus[0]), float(q_nus[1]), float(q_nus[2]), float(q_nus[3])]
        }
        new_ego_poses.append(ego_record)

        # 为该时间戳下的每个传感器文件生成 sample_data 记录
        for sensor, full_path in file_list:
            calib_token = sensor_calib_map.get(sensor)
            if calib_token is None:
                print(f"Warning: no calibrated_sensor_token for {sensor}, skipping {full_path}")
                continue

            rel_path = os.path.join('sweeps', sensor, os.path.basename(full_path)).replace('\\', '/')
            if sensor == 'LIDAR_TOP':
                fileformat = "pcd.bin"
            else:
                ext = os.path.splitext(full_path)[1].lstrip('.').lower()
                fileformat = ext

            sd_record = {
                "token": uuid.uuid4().hex,
                "sample_token": sample_token,
                "ego_pose_token": ego_token,      # 共享同一个 ego_pose
                "calibrated_sensor_token": calib_token,
                "filename": rel_path,
                "fileformat": fileformat,
                "is_key_frame": False,
                "timestamp": timestamp_us
            }

            if sensor.startswith('CAM'):
                try:
                    w, h = get_image_size(full_path)
                    sd_record["width"] = w
                    sd_record["height"] = h
                except Exception as e:
                    print(f"Warning: cannot read image size for {full_path}: {e}")
                    continue

            new_sample_data.append(sd_record)

    print(f"Skipped {skipped_no_keyframe} sweep files with no following keyframe.")

    # 合并并更新 ego_pose.json
    all_ego_poses = ego_pose_list + new_ego_poses
    all_ego_poses.sort(key=lambda x: x['timestamp'])
    with open(ego_pose_path, 'w') as f:
        json.dump(all_ego_poses, f, indent=2)
    print(f"Updated ego_pose.json with total {len(all_ego_poses)} entries.")

    # 合并 sample_data 并重新建立链表（按传感器和场景）
    all_sample_data = sample_data_list + new_sample_data

    # 建立 sample_token -> scene_token 映射
    sample_to_scene = {s['token']: s.get('scene_token', '') for s in samples}

    # 按 (传感器, 场景) 分组
    groups = defaultdict(list)
    for sd in all_sample_data:
        parts = sd['filename'].split('/')
        if len(parts) < 2:
            continue
        sensor = parts[-2]
        sample_token = sd.get('sample_token')
        if not sample_token or sample_token not in sample_to_scene:
            continue
        scene_token = sample_to_scene[sample_token]
        groups[(sensor, scene_token)].append(sd)

    # 每组内按时间戳排序，设置 prev/next
    updated_sample_data = []
    for (sensor, scene_token), entries in groups.items():
        entries.sort(key=lambda x: x['timestamp'])
        for i, entry in enumerate(entries):
            entry['prev'] = entries[i-1]['token'] if i > 0 else ""
            entry['next'] = entries[i+1]['token'] if i < len(entries)-1 else ""
            updated_sample_data.append(entry)

    updated_sample_data.sort(key=lambda x: x['timestamp'])
    with open(sample_data_path, 'w') as f:
        json.dump(updated_sample_data, f, indent=2)
    print(f"Updated sample_data.json with total {len(updated_sample_data)} entries.")

    print("Done.")

if __name__ == "__main__":
    main()