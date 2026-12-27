#!/usr/bin/env python3
"""Turn a EuRoC rosbag and its ground-truth csv into the ASL folder format that the code reads.

The images keep their pixels; a file is named after the time stamp of the message header.

usage: python3 bag_to_asl.py <bag> <ground truth csv> <euroc folder>/<sequence>
"""
import pathlib
import shutil
import sys

import cv2
import numpy as np
from rosbags.highlevel import AnyReader

TOPICS = {"/cam0/image_raw": "cam0", "/cam1/image_raw": "cam1"}


def main():
    """Write the two image folders and the ground truth."""
    bag, truth, out = map(pathlib.Path, sys.argv[1:4])
    for cam in TOPICS.values():
        (out / "mav0" / cam / "data").mkdir(parents=True, exist_ok=True)
    count = dict.fromkeys(TOPICS.values(), 0)
    with AnyReader([bag]) as reader:
        links = [c for c in reader.connections if c.topic in TOPICS]
        for link, _, raw in reader.messages(connections=links):
            msg = reader.deserialize(raw, link.msgtype)
            if msg.encoding != "mono8":
                raise SystemExit(f"unexpected encoding {msg.encoding}")
            image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            cam = TOPICS[link.topic]
            cv2.imwrite(str(out / "mav0" / cam / "data" / f"{stamp}.png"), image[:, :msg.width])
            count[cam] += 1
    folder = out / "mav0/state_groundtruth_estimate0"
    folder.mkdir(exist_ok=True)
    shutil.copyfile(truth, folder / "data.csv")
    print(f"[bag] {out}: {count}")


if __name__ == "__main__":
    main()
