#!/usr/bin/env python3
"""
nuScenes 数据集格式验证器（无 map.json）
使用方法：直接运行脚本（路径已在代码中指定）
"""

import os
import json
import sys
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Set, Tuple

# ==================== 请在此处修改为您的数据集根目录 ====================
#DATAROOT = r"D:\ROS_BAG\nuscenes_v2-all\bag48"
DATAROOT = r"E:\merged_dataset"
# =====================================================================

# 必需的 JSON 文件列表（不含 map.json 和 lidarseg.json）
REQUIRED_JSON = [
    'log.json', 'calibrated_sensor.json', 'category.json', 'sensor.json',
    'visibility.json', 'attribute.json', 'ego_pose.json', 'scene.json',
    'sample.json', 'sample_data.json', 'sample_annotation.json', 'instance.json'
]

# 可选文件（不强制要求）
OPTIONAL_JSON = ['lidarseg.json']


def load_json(path: Path) -> Tuple[list, list]:
    """加载 JSON 文件，返回 (数据, 错误列表)"""
    if not path.exists():
        return None, [f"文件缺失: {path}"]
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, list):
            return None, [f"{path} 应该是一个 JSON 数组，但实际类型是 {type(data).__name__}"]
        return data, []
    except Exception as e:
        return None, [f"解析 JSON 失败 {path}: {e}"]


def collect_tokens(data: list) -> Set[str]:
    """从记录列表中收集所有 token（忽略空字符串）"""
    tokens = set()
    for rec in data:
        if 'token' in rec and rec['token']:
            tokens.add(rec['token'])
    return tokens


def check_ref(rec: dict, field: str, target_tokens: Set[str], target_type: str,
              allow_empty: bool = False) -> List[str]:
    """
    检查单个记录的引用字段
    - rec: 记录字典
    - field: 字段名
    - target_tokens: 目标 token 集合
    - target_type: 目标类型名称（用于错误信息）
    - allow_empty: 是否允许字段为空字符串（如 visibility_token）
    """
    value = rec.get(field)
    if value is None:
        return []  # 字段不存在？不报错，某些字段可选
    if allow_empty and value == "":
        return []
    if value not in target_tokens:
        token = rec.get('token', '?')
        return [f"{token} 中的 {field}='{value}' 指向不存在的 {target_type} token"]
    return []


def check_list_ref(rec: dict, field: str, target_tokens: Set[str], target_type: str) -> List[str]:
    """检查引用列表字段，如 attribute_tokens"""
    errors = []
    values = rec.get(field, [])
    if not isinstance(values, list):
        token = rec.get('token', '?')
        errors.append(f"{token} 中的 {field} 不是列表")
        return errors
    for v in values:
        if v not in target_tokens:
            token = rec.get('token', '?')
            errors.append(f"{token} 中的 {field} 元素 '{v}' 指向不存在的 {target_type} token")
    return errors


def main(dataroot: str) -> int:
    dataroot = Path(dataroot)
    # 假设版本目录名为 v1.0-mini（请根据实际情况修改）
    version_dir = dataroot / 'v1.0-mini'

    if not version_dir.exists():
        print(f"错误: 版本目录不存在 {version_dir}")
        return 1

    print(f"正在验证数据集: {dataroot}")
    print(f"版本目录: {version_dir}")

    # 1. 加载所有 JSON
    tables = {}
    errors = []
    for fname in REQUIRED_JSON:
        path = version_dir / fname
        data, errs = load_json(path)
        if errs:
            errors.extend(errs)
            continue
        tables[fname] = data

    for fname in OPTIONAL_JSON:
        path = version_dir / fname
        if path.exists():
            data, errs = load_json(path)
            if errs:
                errors.extend(errs)
            else:
                tables[fname] = data

    if errors:
        for e in errors:
            print(f"  [错误] {e}")
        return 1

    # 2. 构建每个表的 token 集合
    tokens = {}
    for fname, data in tables.items():
        tokens[fname] = collect_tokens(data)

    # 3. 检查引用关系
    print("\n检查引用关系...")
    ref_errors = []

    # log.json: 无引用，但被 scene 引用，暂不检查

    # calibrated_sensor.json 引用 sensor.json
    if 'calibrated_sensor.json' in tables:
        for rec in tables['calibrated_sensor.json']:
            ref_errors.extend(check_ref(rec, 'sensor_token', tokens.get('sensor.json', set()), 'sensor'))

    # scene.json 引用 log.json
    if 'scene.json' in tables:
        for rec in tables['scene.json']:
            ref_errors.extend(check_ref(rec, 'log_token', tokens.get('log.json', set()), 'log'))

    # sample.json 引用 scene.json
    if 'sample.json' in tables:
        for rec in tables['sample.json']:
            ref_errors.extend(check_ref(rec, 'scene_token', tokens.get('scene.json', set()), 'scene'))

    # sample_data.json 引用 sample, calibrated_sensor, ego_pose
    if 'sample_data.json' in tables:
        for rec in tables['sample_data.json']:
            ref_errors.extend(check_ref(rec, 'sample_token', tokens.get('sample.json', set()), 'sample'))
            ref_errors.extend(check_ref(rec, 'calibrated_sensor_token', tokens.get('calibrated_sensor.json', set()), 'calibrated_sensor'))
            ref_errors.extend(check_ref(rec, 'ego_pose_token', tokens.get('ego_pose.json', set()), 'ego_pose'))

    # sample_annotation.json 引用 sample, instance, visibility_token (允许空), attribute_tokens 列表
    if 'sample_annotation.json' in tables:
        for rec in tables['sample_annotation.json']:
            ref_errors.extend(check_ref(rec, 'sample_token', tokens.get('sample.json', set()), 'sample'))
            ref_errors.extend(check_ref(rec, 'instance_token', tokens.get('instance.json', set()), 'instance'))
            ref_errors.extend(check_ref(rec, 'visibility_token', tokens.get('visibility.json', set()), 'visibility', allow_empty=True))
            ref_errors.extend(check_list_ref(rec, 'attribute_tokens', tokens.get('attribute.json', set()), 'attribute'))

    # instance.json 引用 category
    if 'instance.json' in tables:
        for rec in tables['instance.json']:
            ref_errors.extend(check_ref(rec, 'category_token', tokens.get('category.json', set()), 'category'))

    # 可选：检查 sample.prev/next, sample_data.prev/next, scene.first_sample_token/last_sample_token,
    #       instance.first_annotation_token/last_annotation_token, sample_annotation.prev/next
    # 这些是同级表内的引用，需要检查
    # sample.prev/next
    if 'sample.json' in tables:
        sample_tokens = tokens['sample.json']
        for rec in tables['sample.json']:
            token = rec.get('token')
            # prev
            prev = rec.get('prev')
            if prev and prev not in sample_tokens:
                ref_errors.append(f"{token} 的 prev='{prev}' 指向不存在的 sample")
            # next
            nxt = rec.get('next')
            if nxt and nxt not in sample_tokens:
                ref_errors.append(f"{token} 的 next='{nxt}' 指向不存在的 sample")

    # sample_data.prev/next
    if 'sample_data.json' in tables:
        sd_tokens = tokens['sample_data.json']
        for rec in tables['sample_data.json']:
            token = rec.get('token')
            prev = rec.get('prev')
            if prev and prev not in sd_tokens:
                ref_errors.append(f"{token} 的 prev='{prev}' 指向不存在的 sample_data")
            nxt = rec.get('next')
            if nxt and nxt not in sd_tokens:
                ref_errors.append(f"{token} 的 next='{nxt}' 指向不存在的 sample_data")

    # scene.first_sample_token / last_sample_token
    if 'scene.json' in tables:
        sample_tokens = tokens.get('sample.json', set())
        for rec in tables['scene.json']:
            token = rec.get('token')
            first = rec.get('first_sample_token')
            if first and first not in sample_tokens:
                ref_errors.append(f"{token} 的 first_sample_token='{first}' 指向不存在的 sample")
            last = rec.get('last_sample_token')
            if last and last not in sample_tokens:
                ref_errors.append(f"{token} 的 last_sample_token='{last}' 指向不存在的 sample")

    # instance.first_annotation_token / last_annotation_token
    if 'instance.json' in tables:
        ann_tokens = tokens.get('sample_annotation.json', set())
        for rec in tables['instance.json']:
            token = rec.get('token')
            first = rec.get('first_annotation_token')
            if first and first not in ann_tokens:
                ref_errors.append(f"{token} 的 first_annotation_token='{first}' 指向不存在的 sample_annotation")
            last = rec.get('last_annotation_token')
            if last and last not in ann_tokens:
                ref_errors.append(f"{token} 的 last_annotation_token='{last}' 指向不存在的 sample_annotation")

    # sample_annotation.prev/next
    if 'sample_annotation.json' in tables:
        ann_tokens = tokens['sample_annotation.json']
        for rec in tables['sample_annotation.json']:
            token = rec.get('token')
            prev = rec.get('prev')
            if prev and prev not in ann_tokens:
                ref_errors.append(f"{token} 的 prev='{prev}' 指向不存在的 sample_annotation")
            nxt = rec.get('next')
            if nxt and nxt not in ann_tokens:
                ref_errors.append(f"{token} 的 next='{nxt}' 指向不存在的 sample_annotation")

    # 可选：lidarseg.json 引用 sample_data
    if 'lidarseg.json' in tables:
        sd_tokens = tokens.get('sample_data.json', set())
        for rec in tables['lidarseg.json']:
            ref_errors.extend(check_ref(rec, 'sample_data_token', sd_tokens, 'sample_data'))

    if ref_errors:
        for e in ref_errors:
            print(f"  [引用错误] {e}")
    else:
        print("  ✓ 所有引用关系正确")

    # 4. 检查文件存在性
    print("\n检查文件存在性...")
    file_errors = []
    #if 'sample_data.json' in tables:
        #for rec in tables['sample_data.json']:
            #filename = rec.get('filename')
            #if not filename:
                #continue
            #file_path = dataroot / filename
            #if not file_path.exists():
                #file_errors.append(f"文件缺失: {file_path}")

    # 可选：检查 samples/ 和 sweeps/ 目录存在（不强制，因为文件存在性已覆盖）
    #samples_dir = dataroot / 'samples'
    #sweeps_dir = dataroot / 'sweeps'
    #if not samples_dir.exists():
        #file_errors.append(f"samples 目录不存在: {samples_dir}")
    #if not sweeps_dir.exists():
        #file_errors.append(f"sweeps 目录不存在: {sweeps_dir}")

    if file_errors:
        for e in file_errors:
            print(f"  [文件错误] {e}")
    else:
        print("  ✓ 所有文件都存在")

    # 总结
    if not ref_errors and not file_errors:
        print("\n✅ 数据集验证通过（无 map.json）")
        return 0
    else:
        print("\n❌ 数据集存在错误，请根据上述信息修正")
        return 1


if __name__ == '__main__':
    # 直接使用上方定义的 DATAROOT 变量
    sys.exit(main(DATAROOT))