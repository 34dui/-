import os
import shutil
import csv
from pathlib import Path

# ==================== 配置 ====================
OUTPUT_ROOT = Path("E:/merged_dataset")

# 相机名称映射（源目录名 -> 目标目录名）
CAM_MAP = {
    "left": "CAM_LEFT",
    "right": "CAM_RIGHT",
    "front": "CAM_FRONT",
    "back": "CAM_BACK",
}

# 所有数据集的 adjust 目录
ADJUST_DIRS = [
    # bag 系列
    r"D:\ROS_BAG\nuscenes-v3\D\bag1_1\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag1_2\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag2_1\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag3_1\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag3_2\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag3_3\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag4_1\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag4_2\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag4_3\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag4_4\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag4_5\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag4_6\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag5_1\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag6_1\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag7_1\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag7_2\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag7_3\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag7_4\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag8_1\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D\bag8_2\adjust",
    # outp 系列
    r"D:\ROS_BAG\nuscenes-v3\D (2)\outp1-1\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D (2)\outp1-2\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D (2)\outp1-3\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D (2)\outp1-4\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D (2)\outp2-1\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D (2)\outp2-2\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D (2)\outp2-3\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D (2)\outp3-1\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D (2)\outp3-2\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D (2)\outp3-3\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D (2)\outp5_1\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D (2)\outp6-1\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D (2)\outp7-1\adjust",
    r"D:\ROS_BAG\nuscenes-v3\D (2)\outp7-2\adjust",
]

# 冲突处理策略：'skip' 表示跳过已存在的文件
CONFLICT_STRATEGY = 'skip'

# ==================== 辅助函数 ====================
def copy_camera_files(src_cam_dir, dst_cam_dir, dataset_name, camera_type, mapping_list):
    """复制相机目录下的所有文件，如果目标文件已存在则跳过"""
    if not src_cam_dir.exists():
        print(f"警告: 相机目录不存在 {src_cam_dir}")
        return
    for file_path in src_cam_dir.iterdir():
        if not file_path.is_file():
            continue
        dst_file = dst_cam_dir / file_path.name
        if dst_file.exists():
            print(f"跳过已存在: {dst_file} (来自 {dataset_name})")
            continue
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file_path, dst_file)
        # 记录映射
        rel_path = dst_file.relative_to(OUTPUT_ROOT)
        mapping_list.append({
            "dataset": dataset_name,
            "camera": camera_type,
            "original_path": str(file_path),
            "new_path": str(rel_path)
        })

def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    # 预先创建所有相机目录（可选，copy时也会自动创建）
    for top in ["samples", "sweeps"]:
        for cam in CAM_MAP.values():
            (OUTPUT_ROOT / top / cam).mkdir(parents=True, exist_ok=True)

    mapping = []

    for adjust_dir in ADJUST_DIRS:
        src_root = Path(adjust_dir)
        if not src_root.exists():
            print(f"警告: 目录不存在 {src_root}，跳过")
            continue

        dataset_name = src_root.parent.name
        print(f"\n处理数据集: {dataset_name}")

        for subdir in ["samples", "sweeps"]:
            src_sub = src_root / subdir
            if not src_sub.exists():
                print(f"警告: {src_sub} 不存在，跳过")
                continue

            for src_cam_name, dst_cam_name in CAM_MAP.items():
                src_cam_dir = src_sub / src_cam_name
                if not src_cam_dir.exists():
                    continue
                dst_cam_dir = OUTPUT_ROOT / subdir / dst_cam_name
                print(f"  复制 {src_cam_dir} -> {dst_cam_dir}")
                copy_camera_files(src_cam_dir, dst_cam_dir, dataset_name, dst_cam_name, mapping)

    # 保存文件映射表
    mapping_csv = OUTPUT_ROOT / "file_mapping.csv"
    with open(mapping_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "camera", "original_path", "new_path"])
        writer.writeheader()
        writer.writerows(mapping)
    print(f"\n完成！共复制 {len(mapping)} 个文件")
    print(f"文件映射表已保存到 {mapping_csv}")

if __name__ == "__main__":
    main()