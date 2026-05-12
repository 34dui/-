import os
import json
import uuid
import glob
import numpy as np
from collections import defaultdict

# ==================== 配置参数（通用） ====================
TIMESTAMP_TOLERANCE = 2          # 微秒
VISIBILITY_TOKEN = "4"           # 固定为 4
RAW_Z_MIN = -3.0                 # 原始激光雷达坐标系下 z 允许范围
RAW_Z_MAX = 3.0
GLOBAL_Z_MIN = -1.3              # 全局坐标系下 translation.z 合理范围
GLOBAL_Z_MAX = 4.7

# 激光雷达到自车后轴中心的平移 (x, y, z) 米（根据您的实际安装调整）
T_LIDAR2EGO = np.array([1.05, 0.0, 1.70])

# 类别映射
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

# ==================== 工具函数 ====================
def quaternion_multiply(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return [w, x, y, z]

def quaternion_rotate_vector(q, v):
    q_w, q_x, q_y, q_z = q
    v_quat = [0.0, v[0], v[1], v[2]]
    q_conj = [q_w, -q_x, -q_y, -q_z]
    temp = quaternion_multiply(q, v_quat)
    res = quaternion_multiply(temp, q_conj)
    return np.array(res[1:4])

def yaw_to_quaternion(yaw):
    return [np.cos(yaw/2), 0.0, 0.0, np.sin(yaw/2)]

def find_closest_timestamp(target_ts, ts_list, tolerance):
    if not ts_list:
        return None, None
    ts_array = np.array(ts_list)
    idx = np.argmin(np.abs(ts_array - target_ts))
    best_ts = ts_array[idx]
    if abs(best_ts - target_ts) <= tolerance:
        return best_ts, idx
    return None, None

def find_base_path(root):
    """
    自动定位包含 category.json 等文件的目录。
    优先尝试 root 本身，如果不存在则尝试 root + '/v1.0-mini'。
    如果都不存在，返回 None。
    """
    if os.path.exists(os.path.join(root, 'category.json')):
        return root
    candidate = os.path.join(root, 'v1.0-mini')
    if os.path.exists(os.path.join(candidate, 'category.json')):
        return candidate
    return None

# ==================== 核心生成函数 ====================
def generate_annotations(nusc_root, label_dirs):
    """
    nusc_root: 数据集根目录（可能直接包含 JSON 文件，也可能包含 v1.0-mini 子目录）
    label_dirs: 标注文件所在目录列表
    """
    base_path = find_base_path(nusc_root)
    if base_path is None:
        print(f"错误：无法找到 category.json 在 {nusc_root} 或其 v1.0-mini 子目录下，跳过")
        return
    print(f"使用基础路径: {base_path}")

    # 加载基础 JSON 文件
    try:
        with open(os.path.join(base_path, 'category.json'), 'r') as f:
            categories = json.load(f)
        category_token_by_name = {cat['name']: cat['token'] for cat in categories}

        with open(os.path.join(base_path, 'attribute.json'), 'r') as f:
            attributes = json.load(f)
        attribute_token_by_name = {attr['name']: attr['token'] for attr in attributes}

        with open(os.path.join(base_path, 'visibility.json'), 'r') as f:
            visibilities = json.load(f)
        if not any(v['token'] == VISIBILITY_TOKEN for v in visibilities):
            print(f"警告：visibility.json 中不存在 token '{VISIBILITY_TOKEN}'，但仍将使用该值。")

        with open(os.path.join(base_path, 'sample.json'), 'r') as f:
            samples = json.load(f)
        sample_by_timestamp = {s['timestamp']: s for s in samples}
        sample_timestamps = list(sample_by_timestamp.keys())

        with open(os.path.join(base_path, 'ego_pose.json'), 'r') as f:
            ego_poses = json.load(f)
        ego_by_timestamp = {ep['timestamp']: ep for ep in ego_poses}
        ego_timestamps = list(ego_by_timestamp.keys())
    except Exception as e:
        print(f"加载基础文件失败 {base_path}: {e}")
        return

    # 收集标注文件
    label_files = []
    for d in label_dirs:
        if os.path.exists(d):
            label_files.extend(glob.glob(os.path.join(d, '*.json')))
        else:
            print(f"警告：标注目录不存在 {d}")
    if not label_files:
        print(f"警告：未找到标注文件，跳过 {nusc_root}")
        return
    print(f"处理 {nusc_root} : 找到 {len(label_files)} 个标注文件")

    all_annotations = []
    instance_groups = {}
    ann_to_folder = {}
    ann_to_source = {}

    processed_keys = set()
    skipped_point0 = 0
    skipped_raw_z_out = 0
    missing_attr_stats = defaultdict(int)
    missing_attr_details = defaultdict(lambda: defaultdict(int))
    attr_source_stats = defaultdict(lambda: defaultdict(int))
    z_anomalies = []

    for lbl_file in label_files:
        basename = os.path.basename(lbl_file)
        parts = basename.split('__')
        if len(parts) < 3:
            print(f"警告: 文件名格式异常，跳过 {basename}")
            continue
        ts_str = parts[-1].replace('.json', '')
        try:
            ts = int(ts_str)
        except ValueError:
            print(f"警告: 无法解析时间戳 {ts_str}，跳过 {basename}")
            continue

        matched_sample_ts, _ = find_closest_timestamp(ts, sample_timestamps, TIMESTAMP_TOLERANCE)
        if matched_sample_ts is None:
            print(f"警告: 未找到时间戳 {ts} 对应的 sample，跳过 {basename}")
            continue
        sample = sample_by_timestamp[matched_sample_ts]
        sample_token = sample['token']
        scene_token = sample['scene_token']

        matched_ego_ts, _ = find_closest_timestamp(ts, ego_timestamps, TIMESTAMP_TOLERANCE)
        if matched_ego_ts is None:
            print(f"警告: 未找到时间戳 {ts} 对应的 ego_pose，跳过 {basename}")
            continue
        ego = ego_by_timestamp[matched_ego_ts]
        ego_trans = np.array(ego['translation'])
        ego_rot = ego['rotation']          # 自车→全局四元数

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
                print(f"警告: 未知 obj_type {obj_type}，跳过")
                continue
            category_name = CATEGORY_MAP[obj_type]
            if category_name not in category_token_by_name:
                print(f"警告: category {category_name} 不在 category.json 中，跳过")
                continue
            category_token = category_token_by_name[category_name]

            # 属性处理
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
                    source = None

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
            dup_key = (sample_token, scene_token, obj_id, category_token)
            if dup_key in processed_keys:
                print(f"警告: 重复标注 sample={sample_token}, obj_id={obj_id}, 文件 {lbl_file}")
                continue
            processed_keys.add(dup_key)

            # 坐标转换
            p_lidar = np.array([obj['psr']['position']['x'],
                                obj['psr']['position']['y'],
                                raw_z])
            p_ego = p_lidar + T_LIDAR2EGO
            p_global = quaternion_rotate_vector(ego_rot, p_ego) + ego_trans

            # 尺寸转换
            scale = obj['psr']['scale']
            size = [scale['y'], scale['x'], scale['z']]

            # 朝向
            yaw = obj['psr']['rotation']['z']
            q_lidar = yaw_to_quaternion(yaw)
            q_global = quaternion_multiply(ego_rot, q_lidar)

            num_lidar_pts = point

            ann_token = uuid.uuid4().hex
            ann = {
                'token': ann_token,
                'sample_token': sample_token,
                'instance_token': None,
                'attribute_tokens': attr_tokens,
                'visibility_token': VISIBILITY_TOKEN,
                'translation': p_global.tolist(),
                'size': size,
                'rotation': q_global,
                'num_lidar_pts': num_lidar_pts,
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
    with open(os.path.join(base_path, 'sample_annotation.json'), 'w') as f:
        json.dump(all_annotations, f, indent=2)
    with open(os.path.join(base_path, 'instance.json'), 'w') as f:
        json.dump(instances, f, indent=2)

    # 输出统计信息
    print(f"  生成 sample_annotation 记录 {len(all_annotations)} 条，instance 记录 {len(instances)} 条")
    print(f"  跳过: point==0 共 {skipped_point0} 条，原始 z 超出 [{RAW_Z_MIN},{RAW_Z_MAX}] 共 {skipped_raw_z_out} 条")
    if all_annotations:
        z_vals = [ann['translation'][2] for ann in all_annotations]
        print(f"  translation.z 范围: 最小 = {min(z_vals):.3f}, 最大 = {max(z_vals):.3f}")
    if z_anomalies:
        print(f"  translation.z 异常: {len(z_anomalies)} 条")

    # 保存辅助文件
    stats_path = os.path.join(base_path, 'sample_annotation_counts.json')
    sample_ann_counts = defaultdict(list)
    for ann in all_annotations:
        sample_ann_counts[ann['sample_token']].append(ann['token'])
    with open(stats_path, 'w') as f:
        json.dump({s: len(t) for s, t in sample_ann_counts.items()}, f, indent=2)

    inst_ann_path = os.path.join(base_path, 'instance_annotations.json')
    sample_by_token = {s['token']: s for s in samples}
    instance_annotations = {}
    for inst in instances:
        ann_tokens = []
        cur = inst['first_annotation_token']
        while cur:
            ann_tokens.append(cur)
            cur = ann_by_token[cur]['next']
        scene_tokens = list({sample_by_token[ann_by_token[tok]['sample_token']]['scene_token'] for tok in ann_tokens})
        instance_annotations[inst['token']] = {
            'category_token': inst['category_token'],
            'nbr_annotations': inst['nbr_annotations'],
            'annotation_tokens': ann_tokens,
            'scene_tokens': scene_tokens
        }
    with open(inst_ann_path, 'w') as f:
        json.dump(instance_annotations, f, indent=2)

    ann_source_path = os.path.join(base_path, 'annotation_to_source.json')
    ann_source_compact = {}
    for ann_token, (lbl_file, obj_idx, obj) in ann_to_source.items():
        ann_source_compact[ann_token] = {
            'file': lbl_file,
            'obj_idx': obj_idx,
            'obj_id': obj.get('obj_id'),
            'obj_type': obj.get('obj_type'),
            'timestamp_in_filename': int(os.path.basename(lbl_file).split('__')[-1].replace('.json', ''))
        }
    with open(ann_source_path, 'w') as f:
        json.dump(ann_source_compact, f, indent=2)

# ==================== 数据集配置列表 ====================
DATASETS = [
    # outp 系列
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp1-1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/4/outp1-1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp1-2", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp1-2"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp1-3", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/4/outp1-3"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp1-4", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp1-4"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp2-1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp2-1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp2-2", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp2-2"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp2-3", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp2-3"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp3-1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/4/outp3-1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp3-2", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/4/outp3-2"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp3-3", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp3-3"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp5_1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/outp5_1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp6-1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/4/outp6-1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp7-1", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/4/outp7-1"]},
    {"nusc_root": "/mnt/d/ROS_BAG/nuscenes_v2-all/outp7-2", "label_dirs": ["/mnt/d/ROS_BAG/win/label/afternoon/4/outp7-2"]},
    # bag 系列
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

# ==================== 批量处理 ====================
def main():
    for ds in DATASETS:
        nusc_root = ds["nusc_root"]
        label_dirs = ds["label_dirs"]
        print(f"\n===== 处理数据集: {nusc_root} =====")
        generate_annotations(nusc_root, label_dirs)

if __name__ == "__main__":
    main()