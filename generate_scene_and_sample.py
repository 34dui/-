#!/usr/bin/env python3
import os
import json
import re
import hashlib
from datetime import datetime, timedelta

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
    """生成 sample token（基于时间戳的 MD5）"""
    return hashlib.md5(str(timestamp).encode()).hexdigest()

def generate_scene_token(scene_name, start_ts, end_ts):
    """生成 scene token（基于场景名+起止时间戳的 MD5）"""
    return hashlib.md5(f"{scene_name}_{start_ts}_{end_ts}".encode()).hexdigest()

def timestamp_to_readable(microsec):
    """将微秒时间戳转换为可读字符串（东八区）"""
    dt = datetime.utcfromtimestamp(microsec / 1_000_000) + timedelta(hours=8)
    return dt.strftime("%H:%M:%S")

def main():
    base_path = "/mnt/d/ROS_BAG"
    log_json_path = os.path.join(base_path, "nuscenes_v2-all", "v1.0-mini", "log.json")
    output_scene_json = os.path.join(base_path, "nuscenes_v2-all", "v1.0-mini", "scene.json")
    output_sample_json = os.path.join(base_path, "nuscenes_v2-all", "v1.0-mini", "sample.json")

    # 数据目录与 logfile 的对应关系
    scene_to_logfile = {
        "outp7-2": "outp7-2.bag"
    }
    data_dirs = {
        "outp7-2": os.path.join(base_path, "nuscenes_v2-all", "samples")
    }

    # 读取 log.json 并构建 logfile -> token 映射
    if not os.path.exists(log_json_path):
        print(f"Error: {log_json_path} not found.")
        return
    with open(log_json_path, 'r') as f:
        logs = json.load(f)
    log_tokens = {log["logfile"]: log["token"] for log in logs if "logfile" in log}

    scenes = []
    samples = []          # 所有 sample 列表（全局，用于输出）
    scene_index = 0        # 全局场景编号

    for scene_name, data_dir in data_dirs.items():
        # 检查对应的 log 是否存在
        logfile = scene_to_logfile[scene_name]
        if logfile not in log_tokens:
            print(f"Warning: logfile '{logfile}' not found in log.json. Skipping {scene_name}.")
            continue
        log_token = log_tokens[logfile]
        print(f"Processing {scene_name} (log token: {log_token}) ...")

        # 收集所有图片的时间戳（去重）
        timestamps = set()
        if not os.path.exists(data_dir):
            print(f"  Warning: Data directory {data_dir} does not exist. Skipping.")
            continue
        for root, _, files in os.walk(data_dir):
            for f in files:
                ts = parse_image_timestamp(f)
                if ts is not None:
                    timestamps.add(ts)

        if not timestamps:
            print(f"  Warning: No images found in {data_dir}")
            continue

        sorted_ts = sorted(timestamps)
        print(f"  Total unique timestamps: {len(sorted_ts)}")

        # 按 20 秒（20,000,000 微秒）分段
        if not sorted_ts:
            continue
        segment_start = sorted_ts[0]
        segment_samples = []   # 当前段的时间戳列表
        segments = []          # 每个元素为 (start_ts, end_ts, timestamps列表)

        for ts in sorted_ts:
            if ts - segment_start < 20_000_000:  # 20秒内
                segment_samples.append(ts)
            else:
                if segment_samples:
                    segments.append((segment_samples[0], segment_samples[-1], segment_samples))
                segment_start = ts
                segment_samples = [ts]
        if segment_samples:
            segments.append((segment_samples[0], segment_samples[-1], segment_samples))

        print(f"  Created {len(segments)} scenes (20s each)")

        # 为每个段生成 scene 和对应的 sample
        for start_ts, end_ts, ts_list in segments:
            # 生成 scene token
            scene_token = generate_scene_token(scene_name, start_ts, end_ts)
            scene_name_str = f"scene-{scene_index:04d}"
            scene_index += 1

            # 计算持续时间
            duration = (end_ts - start_ts) / 1_000_000.0
            start_time_str = timestamp_to_readable(start_ts)
            end_time_str = timestamp_to_readable(end_ts)
            description = f"Recorded from {start_time_str} to {end_time_str} ({duration:.1f}s) in chongqing-urban, China."

            # 该场景内所有 sample 按时间戳排序
            scene_samples = sorted(ts_list)
            nbr_samples = len(scene_samples)

            # 生成 sample 列表，同时记录每个 sample 的 token
            sample_tokens = [generate_sample_token(ts) for ts in scene_samples]

            # 设置 prev/next 关系
            sample_entries = []
            for i, (ts, token) in enumerate(zip(scene_samples, sample_tokens)):
                prev_token = sample_tokens[i-1] if i > 0 else ""
                next_token = sample_tokens[i+1] if i < len(sample_tokens)-1 else ""
                sample_entry = {
                    "token": token,
                    "timestamp": ts,
                    "scene_token": scene_token,
                    "next": next_token,
                    "prev": prev_token
                }
                sample_entries.append(sample_entry)

            # 添加到全局 samples 列表
            samples.extend(sample_entries)

            # 创建 scene 条目
            scene_entry = {
                "token": scene_token,
                "name": scene_name_str,
                "description": description,
                "log_token": log_token,
                "nbr_samples": nbr_samples,
                "first_sample_token": sample_tokens[0],
                "last_sample_token": sample_tokens[-1]
            }
            scenes.append(scene_entry)

    # 写入 scene.json
    os.makedirs(os.path.dirname(output_scene_json), exist_ok=True)
    with open(output_scene_json, 'w') as f:
        json.dump(scenes, f, indent=2)
    print(f"\nScene JSON saved to: {output_scene_json}")

    # 写入 sample.json
    with open(output_sample_json, 'w') as f:
        json.dump(samples, f, indent=2)
    print(f"Sample JSON saved to: {output_sample_json}")

    print(f"\nDone! Generated {len(scenes)} scenes and {len(samples)} samples.")

if __name__ == "__main__":
    main()