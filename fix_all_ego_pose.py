#!/usr/bin/env python3
import json
import os
import glob

def conjugate_quaternion(q):
    """对四元数 [w, x, y, z] 取共轭（即逆旋转）"""
    w, x, y, z = q
    return [w, -x, -y, -z]

def fix_ego_pose_in_place(file_path):
    """原地修复 ego_pose.json，返回是否成功"""
    if not os.path.exists(file_path):
        print(f"  ❌ 文件不存在: {file_path}")
        return False

    backup_path = file_path + ".backup"
    try:
        os.rename(file_path, backup_path)
    except Exception as e:
        print(f"  ❌ 备份失败: {e}")
        return False

    try:
        with open(backup_path, 'r') as f:
            data = json.load(f)

        count = 0
        for item in data:
            if 'rotation' in item:
                item['rotation'] = conjugate_quaternion(item['rotation'])
                count += 1

        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"  ✅ 修复 {count} 条记录，备份已保存至 {backup_path}")
        return True
    except Exception as e:
        print(f"  ❌ 修复失败: {e}")
        os.rename(backup_path, file_path)  # 恢复备份
        return False

def main():
    # 要处理的数据集根目录列表（每个目录下应直接包含 ego_pose.json）
    DATASET_ROOTS = [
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
         r"D:\ROS_BAG\win\bag1_1",
         r"D:\ROS_BAG\win\bag1_2",
         r"D:\ROS_BAG\win\bag2_1",
         r"D:\ROS_BAG\win\bag3_1",
         r"D:\ROS_BAG\win\bag3_2",
         r"D:\ROS_BAG\win\bag3_3",
         r"D:\ROS_BAG\win\bag4_1",
         r"D:\ROS_BAG\win\bag4_2",
         r"D:\ROS_BAG\win\bag4_3",
         r"D:\ROS_BAG\win\bag4_4",
         r"D:\ROS_BAG\win\bag4_5",
         r"D:\ROS_BAG\win\bag4_6",
         r"D:\ROS_BAG\win\bag5_1",
         r"D:\ROS_BAG\win\bag6_1",
         r"D:\ROS_BAG\win\bag7_1",
         r"D:\ROS_BAG\win\bag7_2",
         r"D:\ROS_BAG\win\bag7_3",
         r"D:\ROS_BAG\win\bag7_4",
         r"D:\ROS_BAG\win\bag8_1",
         r"D:\ROS_BAG\win\bag8_2",
        # 可继续添加更多...
    ]

    print("开始批量修复 ego_pose.json ...\n")
    total_success = 0
    for root in DATASET_ROOTS:
        ego_path = os.path.join(root, "ego_pose.json")
        print(f"处理目录: {root}")
        if fix_ego_pose_in_place(ego_path):
            total_success += 1
        print()

    print(f"全部完成。成功修复 {total_success}/{len(DATASET_ROOTS)} 个文件。")

if __name__ == "__main__":
    main()