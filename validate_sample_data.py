#!/usr/bin/env python3
import json
from collections import defaultdict

def main():
    base_path = "/mnt/d/ROS_BAG/nuscenes_v2-all/v1.0-mini"
    sample_json = f"{base_path}/sample.json"
    sample_data_json = f"{base_path}/sample_data.json"

    # 读取 sample.json
    with open(sample_json, 'r') as f:
        samples = json.load(f)
    sample_tokens = {s['token'] for s in samples}
    sample_time_map = {s['token']: s['timestamp'] for s in samples}
    print(f"Loaded {len(samples)} samples.")

    # 读取 sample_data.json
    with open(sample_data_json, 'r') as f:
        sample_data = json.load(f)
    print(f"Loaded {len(sample_data)} sample_data entries.")

    # 按 sample_token 分组
    per_sample = defaultdict(list)
    for sd in sample_data:
        per_sample[sd['sample_token']].append(sd)

    # 检查每个 sample 是否包含 5 个传感器
    calib_to_channel = {
        "713517b2b3b1428db4c3a8638d3f0e77": "CAM_RIGHT",
        "824628b3c4d542e19e7f8a6d5b0c1a2e": "CAM_LEFT",
        "935619c4d5a6e2f1b8c9d7e6f5a4b3c3": "CAM_BACK",
        "a357b4c5d6e7f8291b0c9d8e7f6a5b4d": "CAM_FRONT",
        "b468c5d6e7f8291a0b9c8d7e6f5a4b3e": "LIDAR_TOP"
    }
    all_channels = set(calib_to_channel.values())

    missing_samples = 0
    for sample_token, entries in per_sample.items():
        if len(entries) != 5:
            print(f"Error: Sample {sample_token} has {len(entries)} entries, expected 5")
            missing_samples += 1
            continue
        present_channels = set()
        for e in entries:
            calib = e['calibrated_sensor_token']
            if calib in calib_to_channel:
                present_channels.add(calib_to_channel[calib])
            else:
                print(f"Warning: Unknown calibrated_sensor_token {calib} in sample {sample_token}")
        if present_channels != all_channels:
            missing = all_channels - present_channels
            print(f"Error: Sample {sample_token} missing channels: {missing}")
            missing_samples += 1

    if missing_samples == 0:
        print("All samples have complete 5 sensor entries.")
    else:
        print(f"Found {missing_samples} samples with incomplete sensor set.")

    # 检查是否有 sample 没有对应的 sample_data
    samples_without_data = sample_tokens - set(per_sample.keys())
    if samples_without_data:
        print(f"Warning: {len(samples_without_data)} samples have no sample_data entries (should be 0).")
        print("First 5 missing tokens:", list(samples_without_data)[:5])
    else:
        print("All samples have corresponding sample_data.")

    # 检查时间戳一致性
    ts_mismatch = 0
    for sd in sample_data:
        sample_token = sd['sample_token']
        sample_ts = sample_time_map.get(sample_token)
        if sample_ts is None:
            continue
        if sd['timestamp'] != sample_ts:
            print(f"Timestamp mismatch: sample_data {sd['token']} timestamp {sd['timestamp']} != sample {sample_token} timestamp {sample_ts}")
            ts_mismatch += 1
    if ts_mismatch == 0:
        print("All sample_data timestamps match their sample timestamps.")
    else:
        print(f"Found {ts_mismatch} timestamp mismatches.")

    # 检查每个传感器通道的 prev/next 链接
    per_calib = defaultdict(list)
    for sd in sample_data:
        per_calib[sd['calibrated_sensor_token']].append(sd)

    link_errors = 0
    for calib, entries in per_calib.items():
        entries.sort(key=lambda x: x['timestamp'])
        for i, e in enumerate(entries):
            # 检查 prev
            if i > 0:
                if e['prev'] != entries[i-1]['token']:
                    print(f"Link error in {calib_to_channel.get(calib, calib)} at index {i}: prev expected {entries[i-1]['token']}, got {e['prev']}")
                    link_errors += 1
            else:
                if e['prev'] != "":
                    print(f"Link error in {calib_to_channel.get(calib, calib)} first entry: prev should be empty, got {e['prev']}")
                    link_errors += 1
            # 检查 next
            if i < len(entries)-1:
                if e['next'] != entries[i+1]['token']:
                    print(f"Link error in {calib_to_channel.get(calib, calib)} at index {i}: next expected {entries[i+1]['token']}, got {e['next']}")
                    link_errors += 1
            else:
                if e['next'] != "":
                    print(f"Link error in {calib_to_channel.get(calib, calib)} last entry: next should be empty, got {e['next']}")
                    link_errors += 1
    if link_errors == 0:
        print("All prev/next links are correct.")
    else:
        print(f"Found {link_errors} link errors.")

    # 检查点云文件后缀和图片尺寸字段
    for sd in sample_data:
        if sd['fileformat'] == 'pcd.bin':
            if not sd['filename'].endswith('.pcd.bin'):
                print(f"Lidar filename error: {sd['filename']} should end with .pcd.bin")
            if 'height' in sd or 'width' in sd:
                print(f"Lidar entry should not have height/width: {sd['token']}")
        elif sd['fileformat'] == 'jpg':
            if not sd['filename'].endswith('.jpg'):
                print(f"Image filename error: {sd['filename']} should end with .jpg")
            if 'height' not in sd or 'width' not in sd:
                print(f"Image entry missing height/width: {sd['token']}")
        else:
            print(f"Unknown fileformat {sd['fileformat']} in {sd['token']}")

    print("Validation complete.")

if __name__ == "__main__":
    main()