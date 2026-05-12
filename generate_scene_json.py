#!/usr/bin/env python3
import os
import json
import re
import hashlib
from datetime import datetime, timedelta
from collections import defaultdict

def parse_image_timestamp(filename):
    """
    从文件名中提取末尾的时间戳（微秒）
    格式示例：n001-2026-02-01-03-13-46-0800__CAM_BACK__1769915627117393.jpg
    """
    match = re.search(r'__(\d+)\.(jpg|pcd|bin)$', filename)
    if match:
        return int(match.group(1))
    return None

def generate_sample_token(timestamp):
    """生成与 sample 一致的 token（基于时间戳的 MD5）"""
    return hashlib.md5(str(timestamp).encode()).hexdigest()

def timestamp_to_readable(microsec):
    """将微秒时间戳转换为可读字符串（东八区）"""
    dt = datetime.utcfromtimestamp(microsec / 1_000_000) + timedelta(hours=8)
    return dt.strftime("%H:%M:%S")

def main():
    base_path = "/mnt/d/ROS_BAG"
    log_json_path = os.path.join(base_path, "nuscenes_v2-all", "v1.0-mini", "log.json")
    output_scene_json = os.path.join(base_path, "nuscenes_v2-all", "v1.0-mini", "scene.json")

    # 数据目录与 log token 的对应关系（从 log.json 中获取）
    with open(log_json_path, 'r') as f:
        logs = json.load(f)
    log_tokens = {
        "ximen-1": logs[0]["token"],   # 第一个 log 对应 ximen-1.bag
        "xiulu-2": logs[1]["token"]    # 第二个 log 对应 xiulu-2.bag
    }

    # 两个数据目录
    data_dirs = {
        "ximen-1": os.path.join(base_path, "nuscenes-v2-1", "samples"),
        "xiulu-2": os.path.join(base_path, "nuscenes-v2-2", "samples")
    }

    scenes = []
    scene_index = 0  # 全局场景编号

    for scene_name, data_dir in data_dirs.items():
        print(f"Processing {scene_name} ...")

        # 收集所有图片的时间戳（去重）
        timestamps = set()
        for root, _, files in os.walk(data_dir):
            for f in files:
                ts = parse_image_timestamp(f)
                if ts is not None:
                    timestamps.add(ts)

        if not timestamps:
            print(f"  Warning: No images found in {data_dir}")
            continue

        # 排序
        sorted_ts = sorted(timestamps)
        print(f"  Total unique timestamps: {len(sorted_ts)}")

        # 按 20 秒分段
        segment_start = sorted_ts[0]
        segment_samples = []
        segments = []   # 每个元素为 (start_ts, end_ts, sample_tokens列表)

        for ts in sorted_ts:
            if ts - segment_start < 20_000_000:  # 20秒内
                segment_samples.append(ts)
            else:
                # 保存当前段
                if segment_samples:
                    segments.append((segment_samples[0], segment_samples[-1], segment_samples))
                # 开始新段
                segment_start = ts
                segment_samples = [ts]

        # 处理最后一段
        if segment_samples:
            segments.append((segment_samples[0], segment_samples[-1], segment_samples))

        print(f"  Created {len(segments)} scenes (20s each)")

        # 为每个段生成 scene
        for start_ts, end_ts, sample_list in segments:
            # 生成场景 token
            scene_token = hashlib.md5(f"{scene_name}_{start_ts}_{end_ts}".encode()).hexdigest()
            # 场景名称（全局递增）
            scene_name_str = f"scene-{scene_index:04d}"
            scene_index += 1

            # 计算持续时间（秒）
            duration = (end_ts - start_ts) / 1_000_000.0

            # 可读时间范围
            start_time_str = timestamp_to_readable(start_ts)
            end_time_str = timestamp_to_readable(end_ts)

            # description
            description = f"Recorded from {start_time_str} to {end_time_str} ({duration:.1f}s) in chongqing-urban, China."

            # 第一个和最后一个 sample token
            first_sample_token = generate_sample_token(start_ts)
            last_sample_token = generate_sample_token(end_ts)

            scene = {
                "token": scene_token,
                "name": scene_name_str,
                "description": description,
                "log_token": log_tokens[scene_name],
                "nbr_samples": len(sample_list),
                "first_sample_token": first_sample_token,
                "last_sample_token": last_sample_token
            }
            scenes.append(scene)

    # 写入 scene.json
    os.makedirs(os.path.dirname(output_scene_json), exist_ok=True)
    with open(output_scene_json, 'w') as f:
        json.dump(scenes, f, indent=2)

    print(f"\nDone! Generated {len(scenes)} scenes.")
    print(f"Scene JSON saved to: {output_scene_json}")

if __name__ == "__main__":
    main()