#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# rebuild_sample_data_linked_list.py

import os
import json
from collections import defaultdict

SAMPLE_DATA_PATH = "/mnt/d/ROS_BAG/nuscenes_v2-all/v1.0-mini/sample_data.json"
SAMPLE_PATH = "/mnt/d/ROS_BAG/nuscenes_v2-all/v1.0-mini/sample.json"

def rebuild_linked_list():
    # 加载 sample 信息，建立 sample_token -> scene_token 映射
    with open(SAMPLE_PATH, 'r') as f:
        samples = json.load(f)
    sample_to_scene = {s['token']: s.get('scene_token', '') for s in samples}

    # 加载 sample_data
    with open(SAMPLE_DATA_PATH, 'r') as f:
        sample_data = json.load(f)

    # 按 (传感器, 场景) 分组
    groups = defaultdict(list)
    for sd in sample_data:
        # 从 filename 提取传感器名，例如 "samples/CAM_BACK/xxx.jpg" 或 "sweeps/CAM_BACK/xxx.jpg"
        parts = sd['filename'].split('/')
        if len(parts) < 2:
            print(f"Warning: cannot determine sensor from {sd['filename']}, skipping linking for this record.")
            continue
        sensor = parts[-2]
        sample_token = sd.get('sample_token')
        if not sample_token or sample_token not in sample_to_scene:
            print(f"Warning: sample_token {sample_token} invalid for {sd['filename']}, skipping linking.")
            continue
        scene_token = sample_to_scene[sample_token]
        groups[(sensor, scene_token)].append(sd)

    # 每个组内按时间戳排序，设置 prev/next
    updated = []
    for (sensor, scene_token), entries in groups.items():
        entries.sort(key=lambda x: x['timestamp'])
        for i, entry in enumerate(entries):
            entry['prev'] = entries[i-1]['token'] if i > 0 else ""
            entry['next'] = entries[i+1]['token'] if i < len(entries)-1 else ""
            updated.append(entry)

    # 可选：全局按时间戳排序（便于查看）
    updated.sort(key=lambda x: x['timestamp'])

    with open(SAMPLE_DATA_PATH, 'w') as f:
        json.dump(updated, f, indent=2)

    print(f"Rebuilt sample_data.json with {len(updated)} entries. All tokens preserved.")

if __name__ == "__main__":
    rebuild_linked_list()