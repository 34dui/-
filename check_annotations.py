import json

# 加载 annotation 到原始文件的映射
with open('/mnt/d/ROS_BAG/nuscenes_v2-all/v1.0-mini/annotation_to_source.json', 'r') as f:
    ann_to_source = json.load(f)

# 加载 sample.json 以获取 sample_token 对应的 scene_token
with open('/mnt/d/ROS_BAG/nuscenes_v2-all/v1.0-mini/sample.json', 'r') as f:
    samples = json.load(f)
sample_to_scene = {s['token']: s['scene_token'] for s in samples}

# 加载 sample_annotation.json 以获取每个 annotation 的 sample_token
with open('/mnt/d/ROS_BAG/nuscenes_v2-all/v1.0-mini/sample_annotation.json', 'r') as f:
    annotations = json.load(f)
ann_to_sample = {ann['token']: ann['sample_token'] for ann in annotations}

# 您提供的 annotation tokens 列表
tokens =[
      "2661977861264505a1d0d6c60d97041d",
      "1db9fe70fff24fe195fc04988dcd6570",
      "3af4e803a5ee4b378dbe3fef3afb4e14",
      "1e51dd705cb549af9414f1e64eb18c26",
      "5299dfaad64a44b398f793d24e1e3649",
      "e18523fa6e254f54b2f597cb8e9dedde",
      "7a85db68f21e44288043f7b8ef3b3494",
      "eb8a66a79cf143ce844ed1d35ece4cb3",
      "50fc4dc815864ef595e4fd625f99e227",
      "9a3018191d0242e6916f46f513093ae1",
      "fb0c74ae7d324321a5b432f929f89b3f",
      "5175aed66911459a9d45f2d464761062",
      "f461522e2aef494ab1a611f11b0b11f4",
      "00b0b36c90f54baaaca37f931b38f445",
      "5d5c8761cd1e4dea85f68a16d6c58890",
      "2eae3e19116e45c08cfd3e5f8018df59",
      "edced2b5fdfa42cfa28f1505fce386f4",
      "51f31625cdba420481a66de6e942176b",
      "52c0db31e5cd445daec5c21fb1a54c46",
      "e5bc2d9a787149ddb5b28ec833e3de0a",
      "3c222230a99547b6991b5437dbffbbca",
      "6548b6a3a0fe401f8fe0282309e3fbe0",
      "23c40bdcc61841d598f81aee19a81ff5",
      "a9d112f383a34f1eacbe777e4e22a264",
      "368e03dbc8e4476e9efbeb13b5d0b02a",
      "38aa0295c4374896b861cc50751e74bd",
      "2ccf7c8b74704606902395db112652d5",
      "85648045e84645f2ae744c9b8ebd07a7",
      "d1894a58568744608d96c0ca11954f4e",
      "05a9e8d1e11c46f5b2a3c4aaab6847b3",
      "66d3d084da6e4272a726f4c5d9fdbc2a",
      "6d2a7b5134874362b05b27ddadf1d528",
      "fbb7d6f7b8cd4563ad836716ad61db03",
      "0f9c67e23564430888bee683b3f80ec8",
      "c1bb6543dc9c47f6ab763aaaf77e8bfd",
      "57bd57d2dedd4e059c54f6e750d8c7f4",
      "cdaf2d2eda5e4f0dbee7e7af7a2458fe",
      "0d8c9e46b861436a863a1bc8827ab5e7",
      "065bfb63e4e04825b4226e1eaafbf1e9",
      "0db46e92d1fe4330b25d839cb5a26004",
      "a3e5c0689aa54fe4b524b75a21d42341",
      "058527a62d6a47bda2e3062e2ab1dd72",
      "32fd4a921262481eac98af028eea7e3a"
    ]

print("Annotation, Sample Token, Scene Token, 原始文件, obj_id, obj_type")
for tok in tokens:
    sample_token = ann_to_sample.get(tok)
    scene_token = sample_to_scene.get(sample_token) if sample_token else None
    src_info = ann_to_source.get(tok, {})
    print(f"{tok}, {sample_token}, {scene_token}, {src_info.get('file')}, {src_info.get('obj_id')}, {src_info.get('obj_type')}")