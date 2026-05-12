import json
import os
import shutil
from pathlib import Path

# 直接指定路径
SRC1 = Path(r"E:\nuscenes_v3")
SRC2 = Path(r"E:\outp-all")
DST = Path(r"E:\nuscenes_v3-all")
print(f"合并{SRC1}和{SRC2}")
# 排除的JSON文件（内容相同，不需要合并）
EXCLUDED_JSON = {
    "calibrated_sensor.json",
    "category.json",
    "visibility.json",
    "attribute.json",
    "sensor.json"
}

def merge_json_files(src1, src2, dst):
    """
    合并两个JSON文件（均为列表），并检查token重复。
    """
    with open(src1, 'r', encoding='utf-8') as f1:
        data1 = json.load(f1)
    with open(src2, 'r', encoding='utf-8') as f2:
        data2 = json.load(f2)

    # 检查数据类型
    if not isinstance(data1, list) or not isinstance(data2, list):
        raise ValueError(f"JSON文件 {src1} 或 {src2} 不是列表格式")

    # 提取所有token，检测重复
    tokens = {}
    merged = []

    def add_item(item, source):
        token = item.get("token")
        if token is None:
            raise ValueError(f"条目缺少'token'字段: {item} (来源 {source})")
        if token in tokens:
            raise ValueError(f"Token重复: {token} 同时出现在 {tokens[token]} 和 {source}")
        tokens[token] = source
        merged.append(item)

    for item in data1:
        add_item(item, src1)
    for item in data2:
        add_item(item, src2)

    # 写入合并后的文件
    with open(dst, 'w', encoding='utf-8') as f:
        json.dump(merged, f, indent=2)
    print(f"已合并: {dst} (共{len(merged)}个条目)")

def copy_directory_with_check(src, dst):
    """
    将src目录下的所有内容复制到dst，若文件已存在则检查内容是否相同。
    """
    for root, dirs, files in os.walk(src):
        rel_path = os.path.relpath(root, src)
        target_dir = os.path.join(dst, rel_path) if rel_path != '.' else dst
        os.makedirs(target_dir, exist_ok=True)

        for file in files:
            src_file = os.path.join(root, file)
            dst_file = os.path.join(target_dir, file)
            if os.path.exists(dst_file):
                # 比较文件内容
                with open(src_file, 'rb') as f_src, open(dst_file, 'rb') as f_dst:
                    if f_src.read() != f_dst.read():
                        raise ValueError(f"文件内容冲突: {dst_file} 与 {src_file} 内容不同")
                # 内容相同则跳过
                print(f"跳过已存在文件: {dst_file}")
            else:
                shutil.copy2(src_file, dst_file)
                #print(f"复制: {src_file} -> {dst_file}")

def main():
    if not SRC1.is_dir() or not SRC2.is_dir():
        print("错误: 源路径不是有效目录")
        return

    # 创建目标目录结构
    os.makedirs(DST, exist_ok=True)
    dst_v1 = DST / "v1.0-mini"
    dst_samples = DST / "samples"
    dst_sweeps = DST / "sweeps"
    os.makedirs(dst_v1, exist_ok=True)

    # 合并 v1.0-mini 中的 JSON 文件
    for json_file in os.listdir(SRC1 / "v1.0-mini"):
        if not json_file.endswith(".json"):
            continue
        if json_file in EXCLUDED_JSON:
            # 直接复制（内容相同）
            src_file = SRC1 / "v1.0-mini" / json_file
            dst_file = dst_v1 / json_file
            shutil.copy2(src_file, dst_file)
            #print(f"复制: {src_file} -> {dst_file}")
        else:
            src1_file = SRC1 / "v1.0-mini" / json_file
            src2_file = SRC2 / "v1.0-mini" / json_file
            if not src1_file.exists() or not src2_file.exists():
                print(f"警告: {json_file} 在其中一个源中不存在，跳过合并")
                continue
            dst_file = dst_v1 / json_file
            merge_json_files(src1_file, src2_file, dst_file)

    # 合并 samples 和 sweeps 目录
    for dir_name in ["samples", "sweeps"]:
        src1_dir = SRC1 / dir_name
        src2_dir = SRC2 / dir_name
        dst_dir = DST / dir_name
        os.makedirs(dst_dir, exist_ok=True)

        if src1_dir.exists():
            copy_directory_with_check(src1_dir, dst_dir)
        if src2_dir.exists():
            copy_directory_with_check(src2_dir, dst_dir)

    print("合并完成！")

if __name__ == "__main__":
    main()