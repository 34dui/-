#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import cv2
import numpy as np
from tqdm import tqdm
from datetime import datetime, timezone, timedelta
import rosbag
from sensor_msgs.msg import Image, PointCloud2
import sensor_msgs.point_cloud2 as pc2
from collections import defaultdict

# -------------------- 配置路径 --------------------
BAG_PATHS = [
    "/mnt/d/ROS_BAG/ximen-1.bag",
    "/mnt/d/ROS_BAG/xiulu-2.bag"
]
SAMPLES_ROOT = "/mnt/d/ROS_BAG/nuscenes_v2-all/samples"
SWEEPS_ROOT = "/mnt/d/ROS_BAG/nuscenes_v2-all/sweeps"

# 时间窗口（微秒），每个bag只提取该区间内的数据
BAG_TIME_WINDOWS = {
    "/mnt/d/ROS_BAG/ximen-1.bag": (1769915627117393, 1769915689120579),  # 第一个区间
    "/mnt/d/ROS_BAG/xiulu-2.bag": (1769914802690281, 1769914921647164)   # 第二个区间
}

# 传感器目录名称（与samples中一致）
SENSOR_DIRS = ["CAM_BACK", "CAM_FRONT", "CAM_LEFT", "CAM_RIGHT", "LIDAR_TOP"]

# 相机话题到传感器的映射（请根据实际情况修改）
TOPIC_TO_SENSOR = {
    "/sync/camera0_img": "CAM_RIGHT",   # 示例，请确认
    "/sync/camera1_img": "CAM_LEFT",
    "/sync/camera2_img": "CAM_BACK",
    "/sync/camera3_img": "CAM_FRONT",
    "/sync/lidar": "LIDAR_TOP"
}

# 允许的时间戳容差（微秒），用于匹配关键帧
TIMESTAMP_TOLERANCE_US = 2

# 北京时区偏移（+8小时）
BEIJING_OFFSET = timedelta(hours=8)

# -------------------- 工具函数 --------------------
def microsec_from_stamp(stamp):
    """将 ros::Time 转换为微秒整数"""
    return stamp.secs * 1000000 + stamp.nsecs // 1000

def stamp_from_microsec(micro):
    """将微秒整数转换为 (secs, nsecs)"""
    secs = micro // 1000000
    nsecs = (micro % 1000000) * 1000
    return secs, nsecs

def get_date_str_from_micro(micro):
    """根据微秒时间戳生成文件名中的日期部分 (东八区)"""
    dt_utc = datetime.fromtimestamp(micro / 1e6, tz=timezone.utc)
    dt_beijing = dt_utc.astimezone(timezone(BEIJING_OFFSET))
    return dt_beijing.strftime("%Y-%m-%d-%H-%M-%S-0800")

def load_keyframe_timestamps(sensor):
    """从 samples/<sensor>/ 目录下读取所有关键帧的时间戳（微秒整数）"""
    sensor_dir = os.path.join(SAMPLES_ROOT, sensor)
    if not os.path.isdir(sensor_dir):
        print(f"警告：目录 {sensor_dir} 不存在，将跳过该传感器")
        return set()
    timestamps = set()
    for fname in os.listdir(sensor_dir):
        if not fname.endswith(('.jpg', '.bin', '.pcd')):
            continue
        parts = fname.split('__')
        if len(parts) < 3:
            continue
        ts_str = parts[-1].split('.')[0]  # 微秒部分
        try:
            ts = int(ts_str)
            timestamps.add(ts)
        except ValueError:
            continue
    print(f"加载 {sensor}: {len(timestamps)} 个关键帧时间戳")
    return timestamps

def is_keyframe(ts, keyframe_set, tolerance=TIMESTAMP_TOLERANCE_US):
    """检查给定时间戳（微秒）是否在关键帧集合中（允许容差）"""
    if ts in keyframe_set:
        return True
    for delta in range(-tolerance, tolerance+1):
        if delta == 0:
            continue
        if (ts + delta) in keyframe_set:
            return True
    return False

def save_image(msg, sensor, micro_ts, sweeps_dir):
    """保存图像为JPG"""
    try:
        if msg.encoding == 'rgb8':
            img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif msg.encoding == 'bgr8':
            img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        else:
            print(f"不支持的图像编码: {msg.encoding}，跳过")
            return
        date_str = get_date_str_from_micro(micro_ts)
        fname = f"n001-{date_str}__{sensor}__{micro_ts}.jpg"
        out_path = os.path.join(sweeps_dir, sensor, fname)
        cv2.imwrite(out_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    except Exception as e:
        print(f"保存图像失败: {e}")

def save_lidar_as_pcd(msg, sensor, micro_ts, sweeps_dir):
    """保存点云为PCD格式 (ASCII)，包含 x y z intensity ring 五个字段"""
    try:
        # 读取点云，包含所有需要的字段
        field_names = ("x", "y", "z", "intensity", "ring")
        points = []
        for p in pc2.read_points(msg, field_names=field_names, skip_nans=True):
            # p 是一个元组，顺序与 field_names 一致
            points.append(p)
        if not points:
            return

        date_str = get_date_str_from_micro(micro_ts)
        fname = f"n001-{date_str}__{sensor}__{micro_ts}.pcd"
        out_path = os.path.join(sweeps_dir, sensor, fname)

        # 写入 ASCII PCD 文件 (v0.7)
        with open(out_path, 'w') as f:
            f.write("# .PCD v0.7 - Point Cloud Data file format\n")
            f.write("VERSION 0.7\n")
            f.write("FIELDS x y z intensity ring\n")
            f.write("SIZE 4 4 4 4 2\n")
            f.write("TYPE F F F F U\n")
            f.write("COUNT 1 1 1 1 1\n")
            f.write(f"WIDTH {len(points)}\n")
            f.write("HEIGHT 1\n")
            f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
            f.write(f"POINTS {len(points)}\n")
            f.write("DATA ascii\n")
            for p in points:
                # p = (x, y, z, intensity, ring)
                # 保留4位小数给坐标，2位小数给intensity，ring作为整数
                f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {p[3]:.2f} {p[4]}\n")
        # print(f"保存点云: {out_path}")  # 可选打印
    except Exception as e:
        print(f"保存点云失败: {e}")
        
# -------------------- 主流程 --------------------
def main():
    # 创建sweeps目录结构
    for sensor in SENSOR_DIRS:
        os.makedirs(os.path.join(SWEEPS_ROOT, sensor), exist_ok=True)

    # 加载所有传感器的关键帧时间戳
    keyframe_sets = {}
    for sensor in SENSOR_DIRS:
        keyframe_sets[sensor] = load_keyframe_timestamps(sensor)

    print("使用手动指定的话题映射:")
    for topic, sensor in TOPIC_TO_SENSOR.items():
        print(f"  {topic} -> {sensor}")

    # 检查映射完整性
    for topic, sensor in TOPIC_TO_SENSOR.items():
        if sensor is None:
            print(f"错误：话题 {topic} 未映射，请设置正确的传感器名称")
            sys.exit(1)

    # 处理每个bag
    total_sweeps = 0
    for bag_path in BAG_PATHS:
        if bag_path not in BAG_TIME_WINDOWS:
            print(f"警告：未找到 {bag_path} 的时间窗口，跳过该bag")
            continue
        min_ts, max_ts = BAG_TIME_WINDOWS[bag_path]
        print(f"\n处理 bag: {bag_path}")
        print(f"时间窗口: {min_ts} 至 {max_ts} 微秒")

        with rosbag.Bag(bag_path, 'r') as bag:
            # 获取总消息数用于进度条
            total_msgs = bag.get_message_count()
            pbar = tqdm(total=total_msgs, desc="提取sweeps", unit="msg")
            for topic, msg, t in bag.read_messages():
                pbar.update(1)
                if topic not in TOPIC_TO_SENSOR:
                    continue
                sensor = TOPIC_TO_SENSOR[topic]
                if sensor is None:
                    continue

                # 计算微秒时间戳
                micro_ts = microsec_from_stamp(msg.header.stamp)

                # 检查是否在时间窗口内
                if micro_ts < min_ts or micro_ts > max_ts:
                    continue

                # 检查是否为关键帧（跳过）
                if is_keyframe(micro_ts, keyframe_sets[sensor], TIMESTAMP_TOLERANCE_US):
                    continue

                # 保存sweep
                if topic == "/sync/lidar":
                    save_lidar_as_pcd(msg, sensor, micro_ts, SWEEPS_ROOT)
                else:
                    save_image(msg, sensor, micro_ts, SWEEPS_ROOT)
                total_sweeps += 1
            pbar.close()

    print(f"\n完成！共提取 {total_sweeps} 个sweeps。")

if __name__ == "__main__":
    main()