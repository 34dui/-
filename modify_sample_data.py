import json
import shutil
import os

def modify_sample_data(json_path):
    # 备份原文件
    backup_path = json_path + ".bak"
    if not os.path.exists(backup_path):
        shutil.copy2(json_path, backup_path)
        print(f"已备份原文件至 {backup_path}")
    else:
        print(f"备份文件已存在，跳过备份: {backup_path}")

    # 读取JSON
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    modified_count = 0
    # 遍历所有条目
    for entry in data:
        # 判断是否为点云数据（可根据fileformat或路径中的LIDAR_TOP）
        # 这里采用 fileformat == "pcd.bin" 作为点云标识
        if entry.get("fileformat") == "pcd.bin":
            old_filename = entry.get("filename", "")
            if old_filename.endswith(".pcd"):
                new_filename = old_filename + ".bin"
                entry["filename"] = new_filename
                modified_count += 1
                print(f"修改: {old_filename} -> {new_filename}")
            elif old_filename.endswith(".pcd.bin"):
                print(f"跳过（已经是 .pcd.bin）: {old_filename}")
            else:
                print(f"警告：点云条目文件名不以 .pcd 结尾，跳过: {old_filename}")

    # 写回JSON
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"修改完成，共更新 {modified_count} 条记录，已保存至 {json_path}")

if __name__ == "__main__":
    file_path = r"D:\ROS_BAG\nuscenes_v2-all\bag7_4\v1.0-mini\sample_data.json"
    modify_sample_data(file_path)