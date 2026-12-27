#!/usr/bin/env python3
"""Run the authors' EuRoC preparation for one sequence (call it from the code folder).

tools/euroc_parser/operate_euroc_data.py keeps the sequence name and the steps as constants, so
this script runs an edited copy of it. The IGEV depth comes from the authors' second script,
tools/euroc_parser/generate_igev_depth.py, which continues after an interruption.

usage: python3 docker/prepare_euroc.py <sequence> cpu|gpu
  cpu: stereo rectification and ground-truth poses       gpu: TransVPR features and IGEV depth

CAM1_D4=-3.55590700e-05 (environment) puts this value, the one in the sensor.yaml of EuRoC, in place
of the 4th distortion coefficient of camera 1 in the script (0.00025262). Images and depth change,
so use another data folder and another work folder for such a run.
"""
import os
import pathlib
import re
import subprocess  # nosec B404
import sys

PARSER = pathlib.Path("tools/euroc_parser")


def operate(scene, steps):
    """Run operate_euroc_data.py for one scene with only the given steps switched on."""
    text = (PARSER / "operate_euroc_data.py").read_text(encoding="utf-8")
    text, found = re.subn(r"scene_names = \[.*?\]", f'scene_names = ["{scene}"]', text,
                          flags=re.S)
    for step in ("stereo_rectify", "depth_sgbm", "depth_igev", "get_gt_pose", "global_feature"):
        text, more = re.subn(rf"run_{step} = (True|False)", f"run_{step} = {step in steps}", text)
        found += more
    if os.environ.get("CAM1_D4"):
        value = float(os.environ["CAM1_D4"])
        text, more = re.subn(r"(cam1_raw_distort = .*), 0\.00025262,", rf"\g<1>, {value!r},", text)
        if more != 1:
            raise SystemExit("operate_euroc_data.py has changed; check CAM1_D4")
        print(f"[demo] camera 1, 4th distortion coefficient: {value!r}")
    if found != 6:
        raise SystemExit("operate_euroc_data.py has changed; check prepare_euroc.py")
    script = PARSER / f"_operate_{scene}.py"
    script.write_text(text, encoding="utf-8")
    subprocess.run([sys.executable, script.name], cwd=PARSER, check=True)  # nosec B603


def main():
    """Run one half of the preparation unless its results are there."""
    scene, part = sys.argv[1:3]
    cam0 = pathlib.Path("euroc") / scene / "mav0/cam0"
    images = len(list((cam0 / "data").glob("*.png")))
    if part == "cpu":
        if not (cam0 / "traj.txt").exists():
            operate(scene, ("stereo_rectify", "get_gt_pose"))
        return
    if len(list((cam0 / "global_features").glob("*.npy"))) < images:
        operate(scene, ("global_feature",))
    if len(list((cam0 / "depth_sceneflow").glob("*.npy"))) < images:
        env = dict(os.environ, PYTHONPATH=os.getcwd())
        subprocess.run([sys.executable, str(PARSER / "generate_igev_depth.py"),  # nosec B603
                        "--cam0_dir", str(cam0)], env=env, check=True)


if __name__ == "__main__":
    main()
