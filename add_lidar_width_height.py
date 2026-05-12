#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os

# 请根据实际路径修改
SAMPLE_DATA_PATH = "D:/ROS_BAG/nuscenes_v2-all/v1.0-mini/sample_data.json"


def add_width_height_to_lidar(sample_data_path):
    # 加载现有数据
    with open(sample_data_path, 'r') as f:
        data = json.load(f)

    modified = 0
    for entry in data:
        # 判断是否为点云：通过 fileformat 字段，常见值 'pcd' 或 'pcd.bin'
        fileformat = entry.get('fileformat', '')
        if fileformat in ('pcd', 'pcd.bin'):
            # 如果缺少 width 或 height，则添加并设为 0
            if 'width' not in entry:
                entry['width'] = 0
                modified += 1
            if 'height' not in entry:
                entry['height'] = 0
                modified += 1

    # 写回文件
    with open(sample_data_path, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"Added width/height fields to {modified} entries (each entry counts as two fields).")


if __name__ == "__main__":
    add_width_height_to_lidar(SAMPLE_DATA_PATH)