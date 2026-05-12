#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import shutil
from pathlib import Path
from collections import defaultdict

def merge_nuscenes_jsons(dataset_roots, output_root, version=None):
    """
    合并多个 nuScenes 格式数据集的 JSON 元数据文件。

    Args:
        dataset_roots: list of str or Path, 每个数据集的根目录。
                       - 如果 version 不为 None，则根目录应包含 version 子目录（例如 /path/to/dataset）
                       - 如果 version 为 None，则根目录直接就是包含 JSON 文件的目录（例如 /path/to/dataset/v1.0-mini）
        output_root: str or Path, 合并后数据集的根目录（输出目录下会创建 version 子目录或直接存放 JSON）
        version: str or None, 版本子目录名。为 None 时表示 dataset_roots 已经指向版本目录。
    """
    dataset_roots = [Path(r) for r in dataset_roots]
    output_root = Path(output_root)

    # 确定输出目录中的版本子目录名
    if version is not None:
        out_version_dir = output_root / version
    else:
        # 如果 version 为 None，则从第一个数据集中提取版本名（假设所有数据集版本名相同）
        # 例如第一个路径为 .../v1.0-mini，则取最后一部分作为版本名
        first_root = dataset_roots[0]
        version_name = first_root.name if first_root.name.startswith('v1.0') else 'v1.0-mini'
        out_version_dir = output_root / version_name
    out_version_dir.mkdir(parents=True, exist_ok=True)

    # 需要合并的 JSON 文件列表（公共文件除外）
    merge_files = [
        "log.json", "ego_pose.json", "scene.json", "sample.json",
        "sample_data.json", "sample_annotation.json", "instance.json"
    ]

    # 公共文件（所有数据集相同，直接复制第一个数据集的）
    common_files = [
        "calibrated_sensor.json", "sensor.json", "category.json",
        "visibility.json", "attribute.json"
    ]

    # 外键字段定义（需要更新的字段，不包括指向公共文件的字段）
    ref_fields = {
        "scene.json": ["log_token", "first_sample_token", "last_sample_token"],
        "sample.json": ["scene_token", "prev", "next"],
        "sample_data.json": ["sample_token", "ego_pose_token", "prev", "next"],
        "sample_annotation.json": ["sample_token", "instance_token", "prev", "next"],
        "instance.json": ["first_annotation_token", "last_annotation_token"],
        "ego_pose.json": [],
        "log.json": []
    }

    # ------------------------------------------------------------
    # 1. 加载所有数据集的文件内容
    # ------------------------------------------------------------
    file_data = {fname: [] for fname in merge_files}  # fname -> list of records per dataset
    for root in dataset_roots:
        # 确定实际 JSON 文件所在目录
        if version is None:
            version_dir = root
        else:
            version_dir = root / version
        if not version_dir.is_dir():
            print(f"警告: 目录不存在 {version_dir}，跳过")
            for fname in merge_files:
                file_data[fname].append([])
            continue
        for fname in merge_files:
            path = version_dir / fname
            if not path.is_file():
                print(f"警告: 文件不存在 {path}，跳过")
                file_data[fname].append([])
                continue
            with open(path, "r", encoding="utf-8") as f:
                records = json.load(f)
            file_data[fname].append(records)

    # ------------------------------------------------------------
    # 2. 检查是否有跨数据集的 token 重复
    # ------------------------------------------------------------
    need_rename = False
    for fname in merge_files:
        all_tokens = set()
        for idx, records in enumerate(file_data[fname]):
            if not records:
                continue
            for rec in records:
                token = rec.get("token")
                if token in all_tokens:
                    print(f"警告: 文件 {fname} 中发现重复 token '{token}' 在数据集 {dataset_roots[idx]}")
                    need_rename = True
                    break
                all_tokens.add(token)
            if need_rename:
                break
        if need_rename:
            break

    # ------------------------------------------------------------
    # 3. 复制公共文件（直接取第一个数据集）
    # ------------------------------------------------------------
    first_root = dataset_roots[0]
    if version is None:
        src_version_dir = first_root
    else:
        src_version_dir = first_root / version
    for cf in common_files:
        src = src_version_dir / cf
        dst = out_version_dir / cf
        if src.exists():
            shutil.copy2(src, dst)
            print(f"复制公共文件: {cf}")
        else:
            print(f"警告: 公共文件不存在 {src}")

    # ------------------------------------------------------------
    # 4. 合并需要处理的 JSON 文件
    # ------------------------------------------------------------
    if not need_rename:
        print("\n未发现 token 重复，直接合并 JSON 文件（不重新生成 token）")
        for fname in merge_files:
            merged_records = []
            for records in file_data[fname]:
                merged_records.extend(records)
            # 排序（如果存在 timestamp 字段）
            if fname in ["ego_pose.json", "sample.json", "sample_data.json"]:
                merged_records.sort(key=lambda x: x.get("timestamp", 0))
            out_path = out_version_dir / fname
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(merged_records, f, indent=2, ensure_ascii=False)
            print(f"写入 {fname}，共 {len(merged_records)} 条记录")
    else:
        print("\n⚠️ 发现 token 重复，将重新生成 token（添加数据集前缀）⚠️")
        prefixes = [f"ds{i}_" for i in range(len(dataset_roots))]

        # 存储最终合并结果
        merged_data = {fname: [] for fname in merge_files}

        for ds_idx, root in enumerate(dataset_roots):
            prefix = prefixes[ds_idx]
            print(f"处理数据集 {root}，前缀 '{prefix}'")

            # 建立该数据集内所有旧 token -> 新 token 的映射
            token_map = {}

            # 第一遍：生成新 token
            dataset_records = {}
            for fname in merge_files:
                records = file_data[fname][ds_idx] if ds_idx < len(file_data[fname]) else []
                if not records:
                    dataset_records[fname] = []
                    continue
                new_records = []
                for rec in records:
                    old_token = rec["token"]
                    new_token = prefix + old_token
                    token_map[old_token] = new_token
                    new_rec = rec.copy()
                    new_rec["token"] = new_token
                    new_records.append(new_rec)
                dataset_records[fname] = new_records

            # 第二遍：更新外键引用
            for fname, records in dataset_records.items():
                fields = ref_fields.get(fname, [])
                for rec in records:
                    for field in fields:
                        if field in rec and rec[field]:
                            old_val = rec[field]
                            if old_val in token_map:
                                rec[field] = token_map[old_val]
                    # 注意：attribute_tokens 列表指向公共文件，不更新
                merged_data[fname].extend(records)

        # 写入合并后的文件
        for fname in merge_files:
            if not merged_data[fname]:
                print(f"警告: {fname} 无数据，跳过")
                continue
            if fname in ["ego_pose.json", "sample.json", "sample_data.json"]:
                merged_data[fname].sort(key=lambda x: x.get("timestamp", 0))
            out_path = out_version_dir / fname
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(merged_data[fname], f, indent=2, ensure_ascii=False)
            print(f"写入 {fname}，共 {len(merged_data[fname])} 条记录")

    print("\n✅ JSON 合并完成！")
    print("注意：图片和点云文件（samples/ 和 sweeps/）未合并，请后续手动处理并更新 sample_data.json 中的 filename 字段。")

# ------------------------------------------------------------
# 使用示例（请修改为实际路径）
# ------------------------------------------------------------
if __name__ == "__main__":
    # 直接传入包含 v1.0-mini 的完整目录
    """
       r"D:\ROS_BAG\nuscenes_v2-all\outp1-1-fix\v1.0-mini",
          r"D:\ROS_BAG\nuscenes_v2-all\outp1-2",
          r"D:\ROS_BAG\nuscenes_v2-all\outp1-3-fix\v1.0-mini",
          r"D:\ROS_BAG\nuscenes_v2-all\outp1-4",
          r"D:\ROS_BAG\nuscenes_v2-all\outp2-1",
          r"D:\ROS_BAG\nuscenes_v2-all\outp2-2",
          r"D:\ROS_BAG\nuscenes_v2-all\outp2-3",
          r"D:\ROS_BAG\nuscenes_v2-all\outp3-1-fix\v1.0-mini",
          r"D:\ROS_BAG\nuscenes_v2-all\outp3-2-fix\v1.0-mini",
          r"D:\ROS_BAG\nuscenes_v2-all\outp3-3",
          r"D:\ROS_BAG\nuscenes_v2-all\outp5_1",
          r"D:\ROS_BAG\nuscenes_v2-all\outp6-1-fix\v1.0-mini",
          r"D:\ROS_BAG\nuscenes_v2-all\outp7-1-fix\v1.0-mini",
          r"D:\ROS_BAG\nuscenes_v2-all\outp7-2-fix\v1.0-mini",
          """
    DATASET_ROOTS = [
        # outp 系列（父目录，内部应有 v1.0-mini 子目录）
        r"D:\ROS_BAG\nuscenes_v2-all\outp1-1",
        r"D:\ROS_BAG\nuscenes_v2-all\outp1-2",
        r"D:\ROS_BAG\nuscenes_v2-all\outp1-3",
        r"D:\ROS_BAG\nuscenes_v2-all\outp1-4",
        r"D:\ROS_BAG\nuscenes_v2-all\outp2-1",
        r"D:\ROS_BAG\nuscenes_v2-all\outp2-2",
        r"D:\ROS_BAG\nuscenes_v2-all\outp2-3",
        r"D:\ROS_BAG\nuscenes_v2-all\outp3-1",
        r"D:\ROS_BAG\nuscenes_v2-all\outp3-2",
        r"D:\ROS_BAG\nuscenes_v2-all\outp3-3",
        r"D:\ROS_BAG\nuscenes_v2-all\outp5_1",
        r"D:\ROS_BAG\nuscenes_v2-all\outp6-1",
        r"D:\ROS_BAG\nuscenes_v2-all\outp7-1",
        r"D:\ROS_BAG\nuscenes_v2-all\outp7-2",

        # bag 系列（假设元数据位于 nuscenes_v2-all 下，而不是 win 下）
        r"D:\ROS_BAG\nuscenes_v2-all\bag1_1",
        r"D:\ROS_BAG\nuscenes_v2-all\bag1_2",
        r"D:\ROS_BAG\nuscenes_v2-all\bag2_1",
        r"D:\ROS_BAG\nuscenes_v2-all\bag3_1",
        r"D:\ROS_BAG\nuscenes_v2-all\bag3_2",
        r"D:\ROS_BAG\nuscenes_v2-all\bag3_3",
        r"D:\ROS_BAG\nuscenes_v2-all\bag4_1",
        r"D:\ROS_BAG\nuscenes_v2-all\bag4_2",
        r"D:\ROS_BAG\nuscenes_v2-all\bag4_3",
        r"D:\ROS_BAG\nuscenes_v2-all\bag4_4",
        r"D:\ROS_BAG\nuscenes_v2-all\bag4_5",
        r"D:\ROS_BAG\nuscenes_v2-all\bag4_6",
        r"D:\ROS_BAG\nuscenes_v2-all\bag5_1",
        r"D:\ROS_BAG\nuscenes_v2-all\bag6_1",
        r"D:\ROS_BAG\nuscenes_v2-all\bag7_1",
        r"D:\ROS_BAG\nuscenes_v2-all\bag7_2",
        r"D:\ROS_BAG\nuscenes_v2-all\bag7_3",
        r"D:\ROS_BAG\nuscenes_v2-all\bag7_4",
        r"D:\ROS_BAG\nuscenes_v2-all\bag8_1",
        r"D:\ROS_BAG\nuscenes_v2-all\bag8_2",
    ]
    OUTPUT_ROOT = r"D:\ROS_BAG\nuscenes_v2-all\merged_dataset-all"

    # version=None 表示 dataset_roots 已经指向版本目录
    merge_nuscenes_jsons(DATASET_ROOTS, OUTPUT_ROOT, version=None)