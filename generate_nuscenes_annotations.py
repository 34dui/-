import os
import json
import uuid
import glob
import numpy as np
from scipy.spatial.transform import Rotation as R
from collections import defaultdict

# ==================== 配置参数 ====================
NUSCENES_ROOT = "/mnt/d/ROS_BAG/nuscenes_v2-all/outp7-2"
LABEL_DIRS = [
    "/mnt/d/ROS_BAG/win/label/afternoon/4/bag7-2"
]
VERSION = "v1.0-mini"

# 激光雷达到自车后轴中心的平移 (x, y, z) 米
T_LIDAR2EGO = np.array([1.05, 0.0, 1.70])

TIMESTAMP_TOLERANCE = 2          # 微秒
VISIBILITY_TOKEN = "4"           # 固定为 4

# 原始激光雷达坐标系下 z 的允许范围（用于过滤无效标注）
RAW_Z_MIN = -3.0
RAW_Z_MAX = 3.0

# 全局坐标系下 translation.z 的合理范围（强制后应为 raw_z + 1.7）
GLOBAL_Z_MIN = -1.3   # 略低于理论最小值（-3.0+1.7）
GLOBAL_Z_MAX = 4.7    # 略高于理论最大值（2.0+1.7）

# ==================== 类别映射（使用细分类别）====================
CATEGORY_MAP = {
    "Car": "vehicle.car",
    "Bus": "vehicle.bus.rigid",
    "Truck": "vehicle.truck",
    "Pedestrian": "human.pedestrian.adult",
    "Bicycle": "vehicle.bicycle",
    "Motorcycle": "vehicle.motorcycle",
    "BicycleRider": "vehicle.bicycle",        # 骑手和车辆共用类别，属性区分
    "MotorcycleRider": "vehicle.motorcycle",
    "MotorcyleRider": "vehicle.motorcycle",   # 拼写错误版本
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

# ==================== 主程序 ====================
def main():
    processed_keys = set()
    base_path = os.path.join(NUSCENES_ROOT, VERSION)

    # 1. 加载基础 JSON 文件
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

    # 2. 收集所有标注文件
    label_files = []
    for d in LABEL_DIRS:
        label_files.extend(glob.glob(os.path.join(d, '*.json')))
    print(f"找到 {len(label_files)} 个标注文件")

    all_annotations = []
    instance_groups = {}                 # 键: (scene_token, obj_id, category_token)
    ann_to_folder = {}                   # token -> folder
    ann_to_source = {}                    # token -> (file, idx, obj) 用于调试

    # 统计
    skipped_point0 = 0
    skipped_raw_z_out = 0
    missing_attr_stats = defaultdict(int)
    missing_attr_details = defaultdict(lambda: defaultdict(int))
    attr_source_stats = defaultdict(lambda: defaultdict(int))

    z_anomalies = []

    # 3. 遍历标注文件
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
        ego_rot = ego['rotation']

        with open(lbl_file, 'r') as f:
            objects = json.load(f)

        folder_name = os.path.basename(os.path.dirname(lbl_file))

        for obj_idx, obj in enumerate(objects):
            # 数据有效性检查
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

            # ---------- 属性处理（按规则）----------
            attr_tokens = []
            reason = None
            source = None

            if obj_type in ['Car', 'Bus', 'Truck','Van']:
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

            # 去重：同一关键帧下同一实例只能有一个 annotation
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
            #p_global[2] = raw_z + 1.7   # 强制高度

            # 尺寸转换 (x,y,z) -> (y,x,z)
            scale = obj['psr']['scale']
            size = [scale['y'], scale['x'], scale['z']]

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

            # 实例分组：使用 scene_token, obj_id, category_token 作为唯一键
            instance_key = (scene_token, obj_id, category_token)
            if instance_key not in instance_groups:
                instance_groups[instance_key] = []
            instance_groups[instance_key].append({
                'token': ann_token,
                'timestamp': matched_sample_ts,
                'category_token': category_token
            })

    # 4. 生成 instance 记录，并填充 next/prev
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

    # 5. 写入文件
    with open(os.path.join(base_path, 'sample_annotation.json'), 'w') as f:
        json.dump(all_annotations, f, indent=2)
    with open(os.path.join(base_path, 'instance.json'), 'w') as f:
        json.dump(instances, f, indent=2)

    print(f"完成！生成 sample_annotation 记录 {len(all_annotations)} 条，instance 记录 {len(instances)} 条。")
    print(f"跳过记录统计：point==0 共 {skipped_point0} 条，原始 z 超出 [{RAW_Z_MIN},{RAW_Z_MAX}] 共 {skipped_raw_z_out} 条。")

    # 6. 输出统计信息
    print("\n===== 数据完整性统计 =====")
    sample_token_exists = sum(1 for ann in all_annotations if ann.get('sample_token'))
    print(f"总 annotations: {len(all_annotations)}")
    print(f"- 有 sample_token 的: {sample_token_exists} ({sample_token_exists/len(all_annotations)*100:.1f}%)")
    attr_nonempty = sum(1 for ann in all_annotations if ann.get('attribute_tokens'))
    attr_empty = len(all_annotations) - attr_nonempty
    print(f"- 有 attribute_tokens 的: {attr_nonempty} ({attr_nonempty/len(all_annotations)*100:.1f}%)")
    print(f"- 无 attribute_tokens 的: {attr_empty} ({attr_empty/len(all_annotations)*100:.1f}%)")

    if all_annotations:
        z_vals = [ann['translation'][2] for ann in all_annotations]
        z_min = min(z_vals)
        z_max = max(z_vals)
        print(f"translation.z 范围: 最小 = {z_min:.3f}, 最大 = {z_max:.3f}")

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

    print(f"\n===== translation.z 异常 (全局 z<{GLOBAL_Z_MIN} 或 z>{GLOBAL_Z_MAX}) 列表 =====")
    if z_anomalies:
        z_anomalies.sort(key=lambda x: x['z'])
        for anom in z_anomalies:
            print(f"z={anom['z']:.3f} (原始z={anom['raw_z']:.3f}) | 文件: {anom['lbl_file']} | obj_id={anom['obj_id']} | type={anom['obj_type']}")
        print(f"总计 {len(z_anomalies)} 条异常")
    else:
        print("无异常")

    # 按文件夹统计实例
    print("\n===== 按文件夹统计实例 =====")
    folder_instances = {}
    cat_token_to_name = {cat['token']: cat['name'] for cat in categories}
    for inst in instances:
        first_ann_token = inst['first_annotation_token']
        folder = ann_to_folder.get(first_ann_token)
        if not folder:
            continue
        cat_token = inst['category_token']
        cat_name = cat_token_to_name.get(cat_token, cat_token)
        folder_instances.setdefault(folder, {}).setdefault(cat_name, 0)
        folder_instances[folder][cat_name] += 1

    for folder, cat_counts in folder_instances.items():
        total = sum(cat_counts.values())
        print(f"\n文件夹: {folder} (共 {total} 个实例)")
        for cat, cnt in sorted(cat_counts.items()):
            print(f"  {cat}: {cnt}")

    # 验证 instance 的 scene 一致性
    print("\n===== 验证 instance 的 scene 一致性 =====")
    sample_by_token = {s['token']: s for s in samples}
    inconsistent_instances = 0
    for inst in instances:
        ann_tokens = []
        cur = inst['first_annotation_token']
        while cur:
            ann_tokens.append(cur)
            cur = ann_by_token[cur]['next']
        scene_tokens = set()
        for tok in ann_tokens:
            ann = ann_by_token[tok]
            sample = sample_by_token[ann['sample_token']]
            scene_tokens.add(sample['scene_token'])
        if len(scene_tokens) > 1:
            inconsistent_instances += 1
            print(f"警告：instance {inst['token']} 包含来自多个 scene 的标注: {scene_tokens}")
    if inconsistent_instances == 0:
        print("所有 instance 均来自单一 scene，验证通过。")
    else:
        print(f"发现 {inconsistent_instances} 个跨场景的 instance。")

    # 统计每个 sample 的 annotation 数量
    print("\n===== 每个 sample 的 annotation 数量统计 =====")
    sample_ann_counts = defaultdict(list)
    for ann in all_annotations:
        sample_ann_counts[ann['sample_token']].append(ann['token'])

    sample_count_total = len(sample_ann_counts)
    print(f"共有 {sample_count_total} 个 sample 包含标注。")
    if sample_count_total > 0:
        counts = [len(tokens) for tokens in sample_ann_counts.values()]
        print(f"  最小: {min(counts)}")
        print(f"  最大: {max(counts)}")
        print(f"  平均: {sum(counts)/len(counts):.2f}")
        print("按 sample 列出标注数量（前20个）：")
        for i, (sample_token, ann_tokens) in enumerate(list(sample_ann_counts.items())[:20]):
            print(f"  sample {sample_token}: {len(ann_tokens)} annotations")
    else:
        print("没有 sample 有标注。")

    stats_path = os.path.join(base_path, 'sample_annotation_counts.json')
    with open(stats_path, 'w') as f:
        json.dump({sample: len(tokens) for sample, tokens in sample_ann_counts.items()}, f, indent=2)
    print(f"详细统计已保存到 {stats_path}")

    # 导出每个 instance 的 annotation 列表
    print("\n===== 导出每个 instance 的 annotation 列表 =====")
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
    inst_ann_path = os.path.join(base_path, 'instance_annotations.json')
    with open(inst_ann_path, 'w') as f:
        json.dump(instance_annotations, f, indent=2)
    print(f"每个 instance 的 annotation 列表已保存到 {inst_ann_path}")

    # 保存 annotation 到原始文件的映射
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
    print(f"annotation 到原始文件的映射已保存到 {ann_source_path}")

if __name__ == '__main__':
    main()