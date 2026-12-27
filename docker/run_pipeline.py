#!/usr/bin/env python3
"""Drive the authors' run_lsg_pipeline_v2.py: measure memory, keep logs, stop and continue.

Call it from a copy of the code that is used for one sequence only (the work folders of the
authors' script are not named after the sequence). Parts that are finished are skipped, and with
--minutes no new part is started after that time (exit status 75: call again to continue).
"""
import argparse
import pathlib
import shutil
import subprocess  # nosec B404
import sys
import time

sys.path.insert(0, str(pathlib.Path.cwd()))
import run_lsg_pipeline_v2 as pipeline  # noqa: E402  (found in the current folder)

FRAMES = {  # bash_scripts/run_euroc_sequence.bash
    "MH_01_easy": (900, 3630), "MH_02_easy": (780, 2990), "MH_03_medium": (350, 2600),
    "MH_04_difficult": (368, 1970), "MH_05_difficult": (400, 2220), "V2_01_easy": (0, 2200),
}
SORT_OLD = """        sort_key = tile_idx.float() * 1e8 - S_old
        sort_order = torch.argsort(sort_key)
"""
SORT_NEW = """        by_score = torch.sort(S_old, descending=True, stable=True).indices
        sort_order = by_score[torch.sort(tile_idx[by_score], stable=True).indices]
"""


def exact_ranking():
    """Sort by (tile, score) without the rounding of the single-precision key."""
    path = pathlib.Path("utils/slam_external.py")
    text = path.read_text(encoding="utf-8")
    if SORT_NEW not in text:
        if text.count(SORT_OLD) != 1:
            raise SystemExit("utils/slam_external.py has changed; check --exact-ranking")
        path.write_text(text.replace(SORT_OLD, SORT_NEW), encoding="utf-8")
    print("[demo] tile ranking: exact (by tile, then by score)")


def main():
    """Run the pipeline for one method."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="V2_01_easy", choices=FRAMES)
    parser.add_argument("--method", required=True, choices=["baseline", "pocket"])
    parser.add_argument("--n-tar-ratio", type=float, help="default: 0.7, the value in the config")
    parser.add_argument("--step", type=int, default=200,
                        help="images per chunk (authors: 200); 100000 = the sequence in one piece")
    parser.add_argument("--exact-ranking", action="store_true")
    parser.add_argument("--frames", type=int, nargs=2, metavar=("START", "END"),
                        help="another range of images, for tests")
    parser.add_argument("--stages", nargs="+", default=["chunks", "loops", "posegraph"],
                        help="only these stages, for tests")
    parser.add_argument("--ate-only", action="store_true",
                        help="authors' --skip_structure_refine: trajectory error, no PSNR")
    parser.add_argument("--minutes", type=float, default=1e9)
    args = parser.parse_args()
    began = time.time()
    work = pathlib.Path(f"euroc_lsg_v2_{args.method}")
    logs = pathlib.Path("results/logs")
    logs.mkdir(parents=True, exist_ok=True)
    if args.exact_ranking:
        exact_ranking()

    def run_cmd(cmd, env=None):
        """Replace the function of the same name in the authors' script."""
        script = pathlib.Path(cmd[1]).stem
        # Loop registration and map refinement are long parts, so each gets a run of its own.
        limit = args.minutes if script == "splatam" else args.minutes / 10
        if time.time() - began > 60 * limit:
            print("[demo] time limit: call again to continue", flush=True)
            raise SystemExit(75)
        name = f"{args.method}_{script}_{pathlib.Path(cmd[2]).stem}" if script != \
            "pose_graph_part_optim" else f"{args.method}_{script}"
        env = dict(env, PYTHONPATH=str(pathlib.Path.cwd()))
        start = time.time()
        with open(logs / f"{name}.log", "w", encoding="utf-8") as log:
            subprocess.run([cmd[0], "docker/peak_memory.py",  # nosec B603
                            f"results/memory_{args.method}.jsonl", *cmd[1:]],
                           stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
        print(f"[demo] {name}: {time.time() - start:.0f} s", flush=True)

    base_config = pipeline.load_base_config

    def load_base_config():
        """Set another pruning ratio if one is asked for."""
        config, module = base_config()
        if args.n_tar_ratio is not None:
            config["pocket_slam"] = dict(config["pocket_slam"], N_tar_ratio=args.n_tar_ratio)
        print("[demo] pocket_slam =", config["pocket_slam"])
        return config, module

    pipeline.run_cmd = run_cmd
    pipeline.load_base_config = load_base_config
    start, end = args.frames or FRAMES[args.scene]
    for stage in args.stages:
        done = work / f".{stage}_done"
        if done.exists():
            continue
        if stage == "loops":  # an interrupted loop stage would be skipped as complete
            for folder in work.glob("*_loops"):
                shutil.rmtree(folder)
        sys.argv = ["run_lsg_pipeline_v2.py", "--mode", args.method, "--stage", stage,
                    "--scene", args.scene, "--start", str(start), "--end", str(end),
                    "--step", str(args.step)]
        if args.ate_only:
            sys.argv.append("--skip_structure_refine")
        pipeline.main()
        done.touch()


if __name__ == "__main__":
    main()
