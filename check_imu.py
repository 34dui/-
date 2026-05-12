#!/usr/bin/env python3
import rosbag
import sys

def main():
    if len(sys.argv) != 3:
        print("Usage: python3 check_imu.py <bagfile> <target_us>")
        sys.exit(1)

    bagfile = sys.argv[1]
    target_us = int(sys.argv[2])          # 微秒
    target_sec = target_us / 1e6          # 秒
    tolerance_us = 2                      # 允许的误差（微秒）

    found = False
    closest = None
    min_diff_us = float('inf')

    with rosbag.Bag(bagfile, 'r') as bag:
        for topic, msg, t in bag.read_messages(topics=['/sync/rtk_imu']):
            # 消息时间戳（秒）
            msg_sec = msg.header.stamp.secs + msg.header.stamp.nsecs / 1e9
            diff_us = abs((msg_sec - target_sec) * 1e6)

            if diff_us <= tolerance_us:
                print(f"Found IMU message within {diff_us:.3f} us at time {msg_sec:.9f} sec")
                print(f"  secs={msg.header.stamp.secs}, nsecs={msg.header.stamp.nsecs}")
                found = True
                break

            if diff_us < min_diff_us:
                min_diff_us = diff_us
                closest = msg

    if not found:
        print(f"No IMU message within {tolerance_us} us of {target_us} us.")
        if closest is not None:
            closest_sec = closest.header.stamp.secs + closest.header.stamp.nsecs / 1e9
            print(f"Closest message is at {closest_sec:.9f} sec, diff = {min_diff_us:.3f} us.")
        else:
            print("No IMU messages found in the bag.")

if __name__ == '__main__':
    main()