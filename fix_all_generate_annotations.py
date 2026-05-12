#!/usr/bin/env python3
import os
import json
import uuid
import glob
import numpy as np
from scipy.spatial.transform import Rotation as R_scipy
from collections import defaultdict

# ==================== 通用配置 ====================
TIMESTAMP_TOLERANCE = 2          # 微秒
VISIBILITY_TOKEN = "4"
T_LIDAR2EGO = np.array([1.05, 0.0, 1.70])
RAW_Z_MIN = -3.0
RAW_Z_MAX = 2.0
GLOBAL_Z_MIN = -1.3
GLOBAL_Z_MAX = 3.7

CATEGORY_MAP = {
    "Car": "vehicle.car",
    "Bus": "vehicle.bus.rigid",
    "Truck": "vehicle.truck",
    "Pedestrian": "human.pedestrian.adult",
    "Bicycle": "vehicle.bicycle",
    "Motorcycle": "vehicle.motorcycle",
    "BicycleRider": "vehicle.bicycle",
    "MotorcycleRider": "vehicle.motorcycle",
    "MotorcyleRider": "vehicle.motorcycle",
    "Van": "vehicle.truck",
}

def find_closest_timestamp(target_ts, ts_list, tolerance):
    if not ts_list:
        return None, None
    ts_array = np.array(ts_list)
    idx = np.argmin(np.abs(ts_array - target_ts))
    best_ts = ts_array[idx]
    if abs(best_ts - target_ts) <= tolerance:
        return best_ts, idx
    return None, None

def process_dataset(nusc_root, label_dirs, global_stats):
    """
    处理单个数据集，生成 sample_annotation.json 和 instance.json
    :param nusc_root: v1.0-mini 目录路径
    :param label_dirs: 原始标注文件夹路径列表
    :param global_stats: 全局统计字典，用于累计总数
    """
    print(f"\n{'='*60}")
    print(f"处理数据集: {nusc_root}")
    print(f"标签目录: {label_dirs}")

    # 提取数据集名称（用于生成异常文件名）
    dataset_name = os.path.basename(nusc_root.rstrip('/').rstrip('\\'))
    if dataset_name == '' or dataset_name == 'v1.0-mini':
        dataset_name = os.path.basename(os.path.dirname(nusc_root.rstrip('/').rstrip('\\')))

    # 1. 加载基础 JSON 文件
    with open(os.path.join(nusc_root, 'category.json'), 'r') as f:
        categories = json.load(f)
    category_token_by_name = {cat['name']: cat['token'] for cat in categories}

    with open(os.path.join(nusc_root, 'attribute.json'), 'r') as f:
        attributes = json.load(f)
    attribute_token_by_name = {attr['name']: attr['token'] for attr in attributes}

    with open(os.path.join(nusc_root, 'visibility.json'), 'r') as f:
        visibilities = json.load(f)
    if not any(v['token'] == VISIBILITY_TOKEN for v in visibilities):
        print(f"警告：visibility.json 中不存在 token '{VISIBILITY_TOKEN}'，但仍将使用该值。")

    with open(os.path.join(nusc_root, 'sample.json'), 'r') as f:
        samples = json.load(f)
    sample_by_timestamp = {s['timestamp']: s for s in samples}
    sample_timestamps = list(sample_by_timestamp.keys())

    with open(os.path.join(nusc_root, 'ego_pose.json'), 'r') as f:
        ego_poses = json.load(f)
    ego_by_timestamp = {ep['timestamp']: ep for ep in ego_poses}
    ego_timestamps = list(ego_by_timestamp.keys())

    # 2. 收集所有标注文件
    label_files = []
    for d in label_dirs:
        if os.path.exists(d):
            found = glob.glob(os.path.join(d, '*.json'))
            label_files.extend(found)
            print(f"  目录 {d}: 找到 {len(found)} 个标注文件")
        else:
            print(f"警告：标签目录不存在，跳过: {d}")
    print(f"总共找到 {len(label_files)} 个标注文件")

    # 累加全局文件数
    global_stats['total_label_files'] += len(label_files)

    all_annotations = []
    instance_groups = {}
    ann_to_folder = {}
    ann_to_source = {}

    skipped_point0 = 0
    skipped_raw_z_out = 0
    missing_attr_stats = defaultdict(int)
    missing_attr_details = defaultdict(lambda: defaultdict(int))
    attr_source_stats = defaultdict(lambda: defaultdict(int))

    z_anomalies = []
    processed_keys = set()

    # ---------- 新增：收集所有有效 Z 值用于统计 ----------
    raw_z_values = []       # 原始雷达系 Z
    global_z_values = []    # 转换后全局 Z

    for lbl_file in label_files:
        basename = os.path.basename(lbl_file)
        parts = basename.split('__')
        if len(parts) < 3:
            continue
        ts_str = parts[-1].replace('.json', '')
        try:
            ts = int(ts_str)
        except ValueError:
            continue

        matched_sample_ts, _ = find_closest_timestamp(ts, sample_timestamps, TIMESTAMP_TOLERANCE)
        if matched_sample_ts is None:
            continue
        sample = sample_by_timestamp[matched_sample_ts]
        sample_token = sample['token']
        scene_token = sample['scene_token']

        matched_ego_ts, _ = find_closest_timestamp(ts, ego_timestamps, TIMESTAMP_TOLERANCE)
        if matched_ego_ts is None:
            continue
        ego = ego_by_timestamp[matched_ego_ts]
        ego_trans = np.array(ego['translation'])
        ego_rot = ego['rotation']

        r_global_to_ego = R_scipy.from_quat([ego_rot[1], ego_rot[2], ego_rot[3], ego_rot[0]])
        r_ego_to_global = r_global_to_ego.inv()

        with open(lbl_file, 'r') as f:
            objects = json.load(f)

        folder_name = os.path.basename(os.path.dirname(lbl_file))

        for obj_idx, obj in enumerate(objects):
            point = obj.get('point', 0)
            if point == 0:
                skipped_point0 += 1
                continue

            raw_z = obj['psr']['position']['z']
            if raw_z < RAW_Z_MIN or raw_z > RAW_Z_MAX:
                skipped_raw_z_out += 1
                continue

            obj_id = str(obj['obj_id'])
            obj_type = obj['obj_type']
            if obj_type not in CATEGORY_MAP:
                continue
            category_name = CATEGORY_MAP[obj_type]
            if category_name not in category_token_by_name:
                continue
            category_token = category_token_by_name[category_name]

            # ---------- 完整的属性处理 ----------
            attr_tokens = []
            reason = None
            source = None

            if obj_type in ['Car', 'Bus', 'Truck', 'Van']:
                if 'obj_attr' not in obj:
                    attr_name = 'vehicle.moving'
                    source = 'default_missing_field'
                else:
                    obj_attr = obj['obj_attr']
                    if obj_attr == 'moving':
                        attr_name = 'vehicle.moving'
                        source = 'value_moving'
                    elif obj_attr == 'stopped':
                        attr_name = 'vehicle.stopped'
                        source = 'value_stopped'
                    elif obj_attr == 'parked':
                        attr_name = 'vehicle.parked'
                        source = 'value_parked'
                    else:
                        attr_name = 'vehicle.moving'
                        source = f'default_unmapped:{obj_attr}'
                if attr_name in attribute_token_by_name:
                    attr_tokens.append(attribute_token_by_name[attr_name])
                else:
                    reason = f'attribute_not_in_json:{attr_name}'

            elif obj_type == 'Pedestrian':
                if 'obj_attr' not in obj:
                    attr_name = 'pedestrian.moving'
                    source = 'default_missing_field'
                else:
                    obj_attr = obj['obj_attr']
                    if obj_attr == 'moving':
                        attr_name = 'pedestrian.moving'
                        source = 'value_moving'
                    elif obj_attr == 'standing':
                        attr_name = 'pedestrian.standing'
                        source = 'value_standing'
                    elif obj_attr == 'sitting_lying_down':
                        attr_name = 'pedestrian.sitting_lying_down'
                        source = 'value_sitting_lying_down'
                    else:
                        attr_name = 'pedestrian.moving'
                        source = f'default_unmapped:{obj_attr}'
                if attr_name in attribute_token_by_name:
                    attr_tokens.append(attribute_token_by_name[attr_name])
                else:
                    reason = f'attribute_not_in_json:{attr_name}'

            elif obj_type in ['Bicycle', 'Motorcycle']:
                attr_name = 'cycle.without_rider'
                if attr_name in attribute_token_by_name:
                    attr_tokens.append(attribute_token_by_name[attr_name])
                    if 'obj_attr' not in obj:
                        source = 'default_missing_field'
                    else:
                        attr_val = obj['obj_attr']
                        source = 'ignore_attr:empty_string' if attr_val == "" else f'ignore_attr:{attr_val}'
                else:
                    reason = f'attribute_not_in_json:{attr_name}'

            elif obj_type in ['BicycleRider', 'MotorcycleRider', 'MotorcyleRider']:
                attr_name = 'cycle.with_rider'
                if attr_name in attribute_token_by_name:
                    attr_tokens.append(attribute_token_by_name[attr_name])
                    if 'obj_attr' not in obj:
                        source = 'default_missing_field'
                    else:
                        attr_val = obj['obj_attr']
                        source = 'ignore_attr:empty_string' if attr_val == "" else f'ignore_attr:{attr_val}'
                else:
                    reason = f'attribute_not_in_json:{attr_name}'

            else:
                reason = 'unknown_type'

            if not attr_tokens:
                missing_attr_stats[obj_type] += 1
                missing_attr_details[obj_type][reason] += 1
            else:
                attr_source_stats[obj_type][source] += 1

            # 去重
            dup_key = (sample_token, obj_id)
            if dup_key in processed_keys:
                continue
            processed_keys.add(dup_key)

            # 坐标转换
            p_lidar = np.array([obj['psr']['position']['x'],
                                obj['psr']['position']['y'],
                                raw_z])
            p_ego = p_lidar + T_LIDAR2EGO
            p_global = r_ego_to_global.apply(p_ego) + ego_trans

            # ---------- 新增：记录有效 Z 值 ----------
            raw_z_values.append(raw_z)
            global_z_values.append(p_global[2])

            scale = obj['psr']['scale']
            size = [scale['y'], scale['x'], scale['z']]

            yaw = obj['psr']['rotation']['z']
            r_lidar = R_scipy.from_euler('z', yaw, degrees=False)
            r_global = r_ego_to_global * r_lidar
            q_global = r_global.as_quat()
            rotation = [q_global[3], q_global[0], q_global[1], q_global[2]]

            ann_token = uuid.uuid4().hex
            ann = {
                'token': ann_token,
                'sample_token': sample_token,
                'instance_token': None,
                'attribute_tokens': attr_tokens,
                'visibility_token': VISIBILITY_TOKEN,
                'translation': p_global.tolist(),
                'size': size,
                'rotation': rotation,
                'num_lidar_pts': point,
                'num_radar_pts': 0,
                'next': '',
                'prev': ''
            }
            all_annotations.append(ann)

            ann_to_folder[ann_token] = folder_name
            ann_to_source[ann_token] = (lbl_file, obj_idx, obj)

            if p_global[2] < GLOBAL_Z_MIN or p_global[2] > GLOBAL_Z_MAX:
                z_anomalies.append({
                    'z': p_global[2],
                    'lbl_file': lbl_file,
                    'obj_id': obj_id,
                    'obj_type': obj_type,
                    'raw_z': raw_z,
                    'translation': p_global.tolist()
                })

            instance_key = (scene_token, obj_id, category_token)
            if instance_key not in instance_groups:
                instance_groups[instance_key] = []
            instance_groups[instance_key].append({
                'token': ann_token,
                'timestamp': matched_sample_ts,
                'category_token': category_token
            })

    # 生成 instance 记录
    instances = []
    ann_by_token = {ann['token']: ann for ann in all_annotations}

    for (scene_token, obj_id, category_token), ann_list in instance_groups.items():
        ann_list.sort(key=lambda x: x['timestamp'])
        nbr = len(ann_list)
        first_token = ann_list[0]['token']
        last_token = ann_list[-1]['token']

        instance_token = uuid.uuid4().hex
        instances.append({
            'token': instance_token,
            'category_token': category_token,
            'nbr_annotations': nbr,
            'first_annotation_token': first_token,
            'last_annotation_token': last_token
        })

        for i, ann_item in enumerate(ann_list):
            ann = ann_by_token[ann_item['token']]
            ann['instance_token'] = instance_token
            if i > 0:
                ann['prev'] = ann_list[i-1]['token']
            if i < nbr-1:
                ann['next'] = ann_list[i+1]['token']

    # 写入文件
    out_ann = os.path.join(nusc_root, 'sample_annotation.json')
    out_inst = os.path.join(nusc_root, 'instance.json')
    with open(out_ann, 'w') as f:
        json.dump(all_annotations, f, indent=2)
    with open(out_inst, 'w') as f:
        json.dump(instances, f, indent=2)

    # 写入异常 Z 值记录文件
    if z_anomalies:
        anomaly_file = os.path.join(nusc_root, f"z_anomalies_{dataset_name}.txt")
        with open(anomaly_file, 'w') as f:
            f.write(f"数据集: {nusc_root}\n")
            f.write(f"异常 Z 值记录数: {len(z_anomalies)}\n")
            f.write("="*80 + "\n")
            for anom in sorted(z_anomalies, key=lambda x: x['z']):
                f.write(f"标注文件: {anom['lbl_file']}\n")
                f.write(f"  obj_id: {anom['obj_id']}, 类型: {anom['obj_type']}\n")
                f.write(f"  原始 Z (雷达系): {anom['raw_z']:.3f}\n")
                f.write(f"  转换后全局 Z: {anom['z']:.3f}\n")
                f.write(f"  全局坐标: {anom['translation']}\n")
                f.write("-"*40 + "\n")
        print(f"  异常记录已保存至: {anomaly_file}")

    print(f"✅ 生成 {len(all_annotations)} 条标注，{len(instances)} 个实例")
    print(f"   - 跳过 point==0: {skipped_point0}")
    print(f"   - 跳过原始z超限: {skipped_raw_z_out}")
    print(f"   - Z值异常记录数: {len(z_anomalies)}")

    # ---------- 新增：Z 范围统计 ----------
    if raw_z_values:
        raw_z_arr = np.array(raw_z_values)
        global_z_arr = np.array(global_z_values)
        print("\n===== Z 值范围统计 =====")
        print(f"原始 Z (雷达系) - 样本数: {len(raw_z_arr)}")
        print(f"  最小值: {np.min(raw_z_arr):.3f}")
        print(f"  最大值: {np.max(raw_z_arr):.3f}")
        print(f"  平均值: {np.mean(raw_z_arr):.3f}")
        print(f"  中位数: {np.median(raw_z_arr):.3f}")
        print(f"转换后全局 Z - 样本数: {len(global_z_arr)}")
        print(f"  最小值: {np.min(global_z_arr):.3f}")
        print(f"  最大值: {np.max(global_z_arr):.3f}")
        print(f"  平均值: {np.mean(global_z_arr):.3f}")
        print(f"  中位数: {np.median(global_z_arr):.3f}")
    else:
        print("\n===== Z 值范围统计: 无有效数据 =====")

    # 输出属性统计（保留原有详细统计）
    if missing_attr_stats:
        print("\n===== 无 attribute_tokens 的 obj_type 分布 =====")
        for obj_type, count in sorted(missing_attr_stats.items(), key=lambda x: -x[1]):
            print(f"  {obj_type}: {count}")
        print("\n===== 无 attribute_tokens 的详细原因 =====")
        for obj_type, reasons in sorted(missing_attr_details.items()):
            print(f"  {obj_type}:")
            for reason, count in sorted(reasons.items()):
                print(f"    {reason}: {count}")
    else:
        print("\n===== 无 attribute_tokens 的记录为 0 =====")

    print("\n===== 属性赋值来源统计（有属性的记录） =====")
    for obj_type, sources in sorted(attr_source_stats.items()):
        total = sum(sources.values())
        print(f"  {obj_type} (共 {total} 条):")
        for src, cnt in sorted(sources.items()):
            print(f"    {src}: {cnt}")

    # 累加全局统计
    global_stats['total_annotations'] += len(all_annotations)
    global_stats['total_instances'] += len(instances)
    return True


# ==================== 批量处理配置（WSL 路径版本，严格遵循原始配置） ====================
DATASET_CONFIGS = [
    # ===== outp 系列（标注位于 afternoon\outpX-Y）=====
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp1-1-fix/v1.0-mini", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp1-1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp1-2", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp1-2"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp1-3-fix/v1.0-mini", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp1-3"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp1-4", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp1-4"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp2-1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp2-1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp2-2", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp2-2"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp2-3", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp2-3"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp3-1-fix/v1.0-mini", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp3-1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp3-2-fix/v1.0-mini", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp3-2"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp3-3", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp3-3"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp5_1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp5_1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp6-1-fix/v1.0-mini", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp6-1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp7-1-fix/v1.0-mini", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp7-1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp7-2-fix/v1.0-mini", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp7-2"]},

    # ===== bag 系列（标注位于 morning\bagX_Y）=====
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag1_1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag1_1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag1_2", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag1_2"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag2_1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag2_1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag3_1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag3_1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag3_2", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag3_2"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag3_3", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag3_3"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag4_1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag4_1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag4_2", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag4_2"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag4_3", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag4_3"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag4_4", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag4_4"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag4_5", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag4_5"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag4_6", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag4_6"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag5_1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag5_1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag6_1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag6_1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag7_1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag7_1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag7_2", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag7_2"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag7_3", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag7_3"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag7_4", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag7_4"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag8_1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag8_1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/bag8_2", "label_dirs": ["/mnt/d/ROS_BAG/win/label/morning/bag8_2"]},
]

if __name__ == '__main__':
    global_stats = {
        'total_label_files': 0,
        'total_annotations': 0,
        'total_instances': 0
    }
    for cfg in DATASET_CONFIGS:
        try:
            process_dataset(cfg["nusc_root"], cfg["label_dirs"], global_stats)
        except Exception as e:
            print(f"❌ 处理失败: {cfg['nusc_root']}，错误: {e}")

    print("\n" + "="*60)
    print("所有数据集处理完毕。")
    print(f"总计处理标注文件数: {global_stats['total_label_files']}")
    print(f"总计生成标注记录数: {global_stats['total_annotations']}")
    print(f"总计生成实例数: {global_stats['total_instances']}")