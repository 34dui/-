#!/usr/bin/env python3
import os
import json
import re
import hashlib
from collections import defaultdict
import numpy as np
import rosbag
from sensor_msgs.msg import Imu, NavSatFix
import pyproj

def parse_image_timestamp(filename):
    """从文件名提取微秒时间戳"""
    match = re.search(r'__(\d+)\.(jpg|pcd|bin)$', filename)
    if match:
        return int(match.group(1))
    return None

def get_utm_zone(lon):
    """根据经度计算UTM分区"""
    return int((lon + 180) / 6) + 1

def quat_to_rot(q):
    """
    将四元数 (w,x,y,z) 转换为旋转矩阵
    假设旋转矩阵 R 满足：全局点 = R * 车辆点 + 平移
    """
    w, x, y, z = q
    R = np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z),     2*(y*z - w*x)],
        [2*(x*z - w*y),         2*(y*z + w*x), 1 - 2*(x*x + y*y)]
    ])
    return R

def main():
    base_path = "/mnt/d/ROS_BAG"
    bag_files = {
        "outp7-2": os.path.join(base_path, "outp7-2.bag")
    }
    data_dirs = {
        "outp7-2": os.path.join(base_path, "nuscenes_v2-all", "samples")
    }
    output_json = os.path.join(base_path, "nuscenes_v2-all", "v1.0-mini", "ego_pose.json")

    # 后轴中心到天线相位中心的偏移（车辆坐标系：x前，y左，z上）
    OFFSET_ANTENNA_VEHICLE = np.array([0.70, -0.22, 1.53])   # 单位：米

    all_ego_poses = []
    transformer = None          # UTM投影转换器，延迟初始化

    for scene_name, bag_path in bag_files.items():
        data_dir = data_dirs[scene_name]
        print(f"Processing {scene_name} ...")

        # ---------- 1. 读取 bag 中的 IMU 和 GPS 消息 ----------
        imu_msgs = {}   # 时间戳(微秒) -> (x, y, z, w)
        gps_msgs = {}   # 时间戳(微秒) -> (纬度, 经度, 海拔)

        with rosbag.Bag(bag_path, 'r') as bag:
            for topic, msg, t in bag.read_messages(topics=['/sync/rtk_imu', '/sync/rtk_fix']):
                ts_micro = msg.header.stamp.secs * 1_000_000 + msg.header.stamp.nsecs // 1000
                if topic == '/sync/rtk_imu':
                    o = msg.orientation
                    imu_msgs[ts_micro] = (o.x, o.y, o.z, o.w)   # 保持ROS顺序 (x,y,z,w)
                elif topic == '/sync/rtk_fix':
                    gps_msgs[ts_micro] = (msg.latitude, msg.longitude, msg.altitude)

        # ---------- 2. 获取所有图片的时间戳，构成帧序列 ----------
        image_timestamps = defaultdict(list)
        for root, _, files in os.walk(data_dir):
            for f in files:
                ts = parse_image_timestamp(f)
                if ts is not None:
                    image_timestamps[ts].append(os.path.join(root, f))

        if not image_timestamps:
            print(f"Warning: No images found in {data_dir}")
            continue

        sorted_ts = sorted(image_timestamps.keys())
        print(f"  Total frames: {len(sorted_ts)} (all as keyframes)")

        # ---------- 3. 对每个关键帧匹配消息并生成 ego_pose ----------
        for frame_ts in sorted_ts:
            # 匹配 IMU 消息（允许 2 微秒误差）
            if frame_ts in imu_msgs:
                imu_data = imu_msgs[frame_ts]
            else:
                imu_ts_array = np.array(list(imu_msgs.keys()))
                nearest_imu = imu_ts_array[np.argmin(np.abs(imu_ts_array - frame_ts))]
                if abs(nearest_imu - frame_ts) <= 2:
                    imu_data = imu_msgs[nearest_imu]
                else:
                    print(f"  Warning: No IMU within 2us for timestamp {frame_ts}")
                    continue

            # 匹配 GPS 消息
            if frame_ts in gps_msgs:
                gps_data = gps_msgs[frame_ts]
            else:
                gps_ts_array = np.array(list(gps_msgs.keys()))
                nearest_gps = gps_ts_array[np.argmin(np.abs(gps_ts_array - frame_ts))]
                if abs(nearest_gps - frame_ts) <= 2:
                    gps_data = gps_msgs[nearest_gps]
                else:
                    print(f"  Warning: No GPS within 2us for timestamp {frame_ts}")
                    continue

            # ---------- 计算后轴中心全局位姿 ----------
            # 提取数据
            q_ros = np.array(imu_data)           # (x,y,z,w)
            lat, lon, alt = gps_data

            # 初始化 UTM 投影（使用第一个关键帧的经度确定分区）
            if transformer is None:
                zone = get_utm_zone(lon)
                transformer = pyproj.Transformer.from_crs(
                    {"proj": 'latlong', "datum": 'WGS84'},
                    {"proj": 'utm', "zone": zone, "ellps": 'WGS84', "south": lat < 0},
                    always_xy=True
                )

            # 天线相位中心全局坐标（UTM东、北、高）
            easting, northing = transformer.transform(lon, lat)
            antenna_global = np.array([easting, northing, alt])

            # ROS四元数 (x,y,z,w) 转 (w,x,y,z) 用于计算
            q = np.array([q_ros[3], q_ros[0], q_ros[1], q_ros[2]])   # (w,x,y,z)

            # 将偏移旋转到全局坐标系
            R = quat_to_rot(q)                       # 旋转矩阵
            offset_global = R @ OFFSET_ANTENNA_VEHICLE

            # 后轴中心全局坐标
            ego_global = antenna_global - offset_global

            # 按用户要求，translation 的 z 分量设为 0
            translation = [ego_global[0], ego_global[1], 0.0]

            # 旋转输出为 nuScenes 顺序 (w,x,y,z) — 与 q 一致
            rotation = [q[0], q[1], q[2], q[3]]

            # 生成唯一 token
            token_str = f"{scene_name}_{frame_ts}"
            token = hashlib.md5(token_str.encode()).hexdigest()

            ego_pose = {
                "token": token,
                "timestamp": frame_ts,
                "translation": translation,
                "rotation": rotation
            }
            all_ego_poses.append(ego_pose)

    # ---------- 4. 按时间戳排序并写入 JSON ----------
    all_ego_poses.sort(key=lambda x: x['timestamp'])
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(all_ego_poses, f, indent=2)

    print(f"Done! Saved {len(all_ego_poses)} ego poses to {output_json}")

if __name__ == "__main__":
    main()