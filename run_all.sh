#!/bin/bash
set -e  # 一旦任何命令出错，立即退出脚本

echo "----------------------------------"
echo "Running generate_ego_pose.py ..."
python3 generate_ego_pose.py

echo "----------------------------------"
echo "Running generate_scene_and_sample.py ..."
python3 generate_scene_and_sample.py

echo "----------------------------------"
echo "Running generate_sample_data.py ..."
python3 generate_sample_data.py

echo "----------------------------------"
echo "Running generate_nuscenes_annotations.py ..."
python3 generate_nuscenes_annotations.py

echo "----------------------------------"
echo "Running add_sweeps_to_nuscenes.py ..."
python3 add_sweeps_to_nuscenes.py

echo "----------------------------------"
echo "Running rebuild_sample_data_linked_list.py ..."
python3 rebuild_sample_data_linked_list.py

echo "----------------------------------"
echo "All scripts completed."
