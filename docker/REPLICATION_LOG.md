---
venue: ICRA
year: 2026
repo: UMN-ZhaoLab__Pocket-SLAM
url: https://github.com/UMN-ZhaoLab/Pocket-SLAM
commit: e3b5ca4
paper: "Pocket-SLAM: Rendering-Area-Aware Pruning for Memory-Efficient 3DGS-SLAM"
languages: Python, C++/CUDA (rasteriser)
ros: none
upstream_docker: none
replication_files: "Dockerfile, Dockerfile.dockerignore, docker/ (requirements.txt, run_demo.sh, fetch_euroc.py, bag_to_asl.py, prepare_euroc.py, run_pipeline.py, peak_memory.py, measure.py, check_result.py)"
base_image: "ubuntu:20.04 (build stage nvidia/cuda:11.6.2-cudnn8-devel-ubuntu20.04)"
gpu_required: "yes, CUDA; peak 3.3 GB with the authors' chunks of 200 images, 5.4 GB for MH_04 in one piece"
data: "EuRoC V2_01_easy (0.9 GB, fetched by the demo) and MH_04_difficult (from a rosbag)"
demo: "LSG-SLAM baseline and Pocket-SLAM: the README's V2_01_easy example, and MH_04_difficult in one piece with the paper's pruning ratio, to test the memory claim"
run_command: "docker build -t pocket-slam:demo . && docker run --rm --gpus all --shm-size=2g --user $(id -u):$(id -g) -v <data>:/data -v <work>:/work pocket-slam:demo"
result: partial
result_detail: "README example V2_01_easy PASS: ATE 6.72 cm baseline and 6.40 cm Pocket (README 6.64, 6.38), PSNR 32.40 and 31.88 dB (32.50, 32.04), 62 % fewer Gaussians; paper sequence MH_04_difficult in one piece FAIL: peak GPU memory only 13 % lower (5.38 to 4.68 GB; paper 60 %, 30.2 to 12.1 GB), ATE 47.7 and 40.8 cm (paper 6 and 5), PSNR 22.4 and 23.0 dB (30.72, 30.55); not faster; a wrong distortion coefficient in the authors' EuRoC script explains the drift of the first 41 frames of MH_04"
fixes: "no upstream file changed; missing packages added (timm, einops, opt_einsum, scipy, scikit-learn, scikit-image, rich); weights from LSG-SLAM with checksums; a folder for a fixed path of the authors' machine; interrupted loop stage repeated instead of skipped"
image_size: 6.6 GB
build_minutes: 9
work_minutes: 1230
date: "2026-12-27"
---

## Summary

Pocket-SLAM is a stereo 3D Gaussian Splatting SLAM. It takes LSG-SLAM and removes Gaussians after the mapping of each frame, with a budget per image tile.
The paper claims about 60 % less peak GPU memory and more than twice the speed at almost the same trajectory error and image quality.

**The README example works.** On EuRoC V2_01_easy both methods come very close to the README table: trajectory error 6.72 cm (README 6.64) for
the baseline and 6.40 cm (6.38) for Pocket-SLAM, PSNR 32.40 dB (32.50) and 31.88 dB (32.04). Pocket-SLAM keeps 62 % fewer Gaussians.

**The memory claim of the paper was not reproduced.** On MH_04_difficult, mapped in one piece with the paper's pruning ratio, the peak falls by only 13 %
(5.38 to 4.68 GB) although 78 % fewer Gaussians are left at the end. The paper has 60 % (30.2 to 12.1 GB). The trajectory error there is 41 to 48 cm instead of 5 to 6 cm, for both methods, so the demo prints **FAIL** for this part.
We found a likely cause for the error: one wrong calibration number in the authors' EuRoC script. With the right number, the drift of the first 41 frames falls from 9.7 to 2.5 cm.

The result is *partial*. No network is trained: only Gaussians and camera poses are optimised, and the networks use released weights.

## Repository

- HEAD e3b5ca4, BSD 3-Clause (from SplaTAM), one branch, no issues, no Docker files. Python 3.10, PyTorch 1.12.1, CUDA 11.6.
- `scripts/splatam.py`: odometry and mapping (50 tracking and 100 mapping iterations per frame). `utils/slam_external.py`: tile budgets and pruning.
- `scripts/loop_closure.py`: finds loops (TransVPR, SuperPoint + LightGlue) and registers each pair with a two-frame run.
- `tools/loop_closure/pose_graph_part_optim.py`: GTSAM pose graph (trajectory error), then 5000 refinement iterations per chunk (PSNR, MS-SSIM, LPIPS).
- `run_lsg_pipeline_v2.py` runs all of this for the baseline and the method on V2_01_easy, in chunks of 200 images with stride 5 (about 40 frames).
- **Licences:** the SuperPoint weights (Magic Leap) may not be redistributed, and the rasteriser (Inria/MPII) is for non-commercial research. The image contains both, so
  **it must not be published**. Users build it themselves.

## Steps

1. **Check for training.** Every optimiser in the scripts works on Gaussians or poses. The weights are the released ones.
2. **Image.** The README's list of packages lacks timm, einops, opt_einsum, scipy, scikit-learn, scikit-image and rich. The weights come from the LSG-SLAM repository at a fixed commit
   (the file `sceneflow.pth` of the README's Google Drive folder is there under the same name).
3. **Data.** V2_01_easy is read from the public EuRoC zip by HTTP ranges (only cameras 0 and 1 and the ground truth). MH_04_difficult comes from a rosbag; `docker/bag_to_asl.py` writes the
   same pixels and time stamps as PNG files. The authors' preparation script then rectifies the images and computes poses, TransVPR features and IGEV-Stereo depth.
4. **Timing chunk** (frames 0-200 of V2_01_easy): 8 minutes, and 3.00 GB for the baseline. In chunks the networks, not the map, set the peak memory. So the memory
   claim needs a long piece. We chose MH_04_difficult (largest memory in Table II, 321 frames) as one piece, with the paper's ratio 0.4.
5. **Criterion**, written after the timing chunk and before the full runs, and not changed (`CRITERION.txt`, `docker/check_result.py`):
   A, V2_01_easy against the README: ATE at most 1.25 x README + 1 cm, PSNR at most 1 dB lower, at least 20 % fewer Gaussians.
   B, MH_04_difficult: ATE at most 1.25 x Table I + 1 cm, Pocket's peak memory at least 30 % below the baseline's (paper 60 %), Pocket's PSNR at most 1 dB below the baseline's.
6. **Runs** on a shared RTX 3090 with 2 CPUs and 24 GB of RAM, one container at a time. The V2 runs were done in parts of 10 to 50 minutes. The first chunk of each V2 run is the timing chunk (same
   settings and seed). Two timing starts and one loop stage stopped with "CUDA out of memory" because other jobs had taken the memory; they were repeated. To avoid this, `peak_memory.py` can reserve 8 GB first;
   the allocated peak that we report is not changed by this.
   GPU time about 10.5 hours.
7. **After the MH_04 result** we looked for the cause of the large trajectory error (next section, "Why MH_04 fails").
8. **Final image.** The runs used the scripts of `docker/` mounted over an earlier build. The image was then built again with the final files: it gives the same check output for both sequences
   without a GPU, and a 4-minute GPU start of the default command (Pocket only) processed 17 frames before we stopped it (`smoke_final.log`).

## Result

*Later tests, with the corrected coefficient and in the authors' chunks for MH_04, are in "Test of this branch" at the end. They
correct two statements of this section: the coefficient is only a part of the cause, and Pocket-SLAM is faster on a free GPU.*

**A. V2_01_easy**, frames 0-2200, 11 chunks, 42 loops, ratio 0.7 as in the config (`check_v201.log`). ATE is the mean error after loop closing, as in the authors' script.

| | ATE cm | ATE RMSE cm | PSNR dB | MS-SSIM | LPIPS | Gaussians | peak GB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| README, baseline | 6.64 | - | 32.50 | 0.984 | 0.037 | - | - |
| **Ours, baseline** | 6.72 | 7.58 | 32.40 | 0.984 | 0.039 | 9,367,721 | 3.17 |
| README, Pocket | 6.38 | - | 32.04 | 0.982 | 0.042 | - | - |
| **Ours, Pocket** | 6.40 | 7.30 | 31.88 | 0.982 | 0.045 | 3,521,479 | 3.04 |

Gaussians are summed over the chunks; the peak is the allocated GPU memory of `splatam.py`. Pocket-SLAM is not faster here: 0.09 against 0.11 frames/s
(only indicative, the GPU was shared).

**B. MH_04_difficult**, frames 368-1970 in one piece, 16 loops, ratio 0.4 (`check_mh04.log`).

| | ATE cm | ATE RMSE cm | PSNR dB | MS-SSIM | LPIPS | Gaussians at the end | peak GB | frames/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Paper, LSG-SLAM | 6 | - | 30.72 | 0.98 | 0.05 | - | 30.2 | 1.1 |
| **Ours, baseline** | 47.69 | 53.82 | 22.38 | 0.889 | 0.190 | 2,447,330 | 5.38 | 0.08 |
| Paper, Pocket | 5 | - | 30.55 | 0.97 | 0.05 | - | 12.1 | 3.3 |
| **Ours, Pocket** | 40.79 | 45.25 | 22.99 | 0.897 | 0.183 | 543,531 | 4.68 | 0.07 |

```
[demo] Pocket-SLAM: peak memory 12.9 % lower, 77.8 % fewer Gaussians
[demo]   ATE baseline: NOT ok
[demo]   ATE pocket: NOT ok
[demo]   memory: NOT ok
[demo]   PSNR pocket against baseline: ok
[demo] RESULT: FAIL
```

- **Memory.** The peak is `torch.cuda.max_memory_allocated` during `splatam.py`, the definition in the authors' `run_full_benchmark.py`. Gaussians are only a small part of it. Over the 22 chunks
  of part A the peak follows 2.86 GB + 0.27 GB per million Gaussians (correlation 0.97, `peak_vs_map.log`). The constant is mostly the networks and does not shrink with pruning. In addition
  `splatam.py` keeps color and depth of every frame in `keyframe_list` (lines 882-884 and 1572-1574): about 5.8 MB per frame by our calculation, 1.8 GB for 321 frames. With 2.4 million Gaussians this gives 5.4 GB, close to
  the measured 5.38 GB. By this estimate even removing all Gaussians would save only about 0.7 GB of 5.4 GB here, so a cut of 60 % is out of reach with this code and sequence. Our 30 % limit was too.
  With pruning the map has at most 1.19 million Gaussians.
- **Speed.** Pocket-SLAM is not faster in either sequence; the paper reports three times the speed on MH_04. Our times are only indicative (shared GPU, 2 CPUs).
- Pocket-SLAM is not worse than the baseline here: its trajectory error and PSNR are slightly better.

### Why MH_04 fails

The estimated trajectory has the right shape but is too short: in each window of 40 frames the ground truth is 4 to 10 % larger (`scale_baseline.log`). On V2_01_easy the factor is between 0.99 and 1.06.
Too short means that the stereo depth is too small, and this points to the right camera. The 4th distortion coefficient of camera 1 in the authors' script is not the one of EuRoC (see below).
It moves the right image sideways and makes the disparity larger, by 0.15 pixels on average and 0.45 near the sides (`distort.log`). That is little in the small Vicon room (median depth 2.6 m) but
2 to 3 % of the depth, and more at the sides, in the machine hall (median 6.6 m).

Test on the first 41 frames of the same piece, baseline, everything equal except this coefficient (`scale_disttest.log`):

| right camera | ground truth / estimate | drift (mean error after alignment) |
| --- | --- | --- |
| coefficient of the repository, 0.00025262 | 1.050 | 9.7 cm |
| coefficient of EuRoC, -3.5559e-05 | 1.008 | 2.5 cm |

We did not repeat the whole sequence with the right value (about 5 more GPU hours for both methods). So it is open whether MH_04 then reaches the 5 to 6 cm of the paper. Did the authors use other
calibration values for the machine hall?

### Findings in the code

- **The rendering-area ranking has no effect.** `pocket_slam_prune` orders the Gaussians of a tile with `sort_key = tile_idx.float() * 1e8 - S_old` (`utils/slam_external.py`, under
  "Sort by (tile_idx ascending, S descending)"). The score is at most 1, and in single precision the spacing of numbers is already 8 at 1e8. So the score is rounded away
  for every tile except tile 0. In a test with random scores none of 299,790 keys differed from `tile * 1e8`, and the kept Gaussians agreed with the exact ranking only at the level of
  chance (0.471, chance 0.470; `rank_test.log`). The tile budgets work; which Gaussians survive inside a tile is arbitrary. Two stable sorts (first score, then tile) solve it:
  `run_pipeline.py --exact-ranking`. This option was **not run** on the sequences, so we do not know how much it changes the results.
- **Pruned and added again.** On V2_01_easy, 31,700 Gaussians are pruned and 31,000 new ones are added per frame on average (`churn.log`). Many successive frames alternate between a large pruning and
  a large addition. Could this be why pruning does not make the method faster?
- **Right camera calibration.** The 4th distortion coefficient of camera 1 in `tools/euroc_parser/operate_euroc_data.py` is 0.00025262; the `sensor.yaml` of EuRoC has -3.5559e-05.
  LSG-SLAM has the same value. See "Why MH_04 fails".
- The paper and the README give a ratio of 0.4; the config uses 0.7, with a comment that it favours quality. The paper says ATE RMSE; the authors' script reports the mean error.
- `load_checkpoint` in `splatam.py` uses `curr_data` before it is defined, so a chunk cannot be continued. `run_lsg_pipeline_v2.py` takes an interrupted loop stage as complete.
  It also writes to `/mnt/hdd/lls/...`, a path of the authors' machine.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/UMN-ZhaoLab__Pocket-SLAM.git
cd UMN-ZhaoLab__Pocket-SLAM
docker build -t pocket-slam:demo .
docker run --rm --gpus all --shm-size=2g --memory=24g --user "$(id -u):$(id -g)" -v <data>:/data -v <work>:/work pocket-slam:demo
```

This runs part A (about 6 hours of GPU time). Finished chunks are kept: the same command continues after an interruption, and `-e MINUTES=20` starts no new chunk after 20 minutes
(exit status 75: run it again).

Part B needs the bag and the ground truth csv of MH_04_difficult:

```
docker run --rm --user "$(id -u):$(id -g)" -v <bags>:/bags:ro -v <data>:/data pocket-slam:demo \
  python docker/bag_to_asl.py /bags/MH_04_difficult.bag /bags/<ground truth>.csv /data/euroc/MH_04_difficult
docker run --rm --gpus all --shm-size=2g --memory=24g --user "$(id -u):$(id -g)" -v <data>:/data -v <work>:/work \
  -e SCENE=MH_04_difficult -e PIPELINE="--step 100000 --n-tar-ratio 0.4" pocket-slam:demo
```

Results are in `<work>/<sequence>/results` (`measured.json`, logs, memory records).

## Limitations / notes

- One of the five sequences of the paper, plus the README example. KITTI, the pruning methods compared in the paper and the version without tile budgets were not run.
- Part B is not the authors' schedule: their script uses chunks of 200 images for every sequence. One piece was needed to make the map large enough for a memory comparison. The refinement
  has 5000 iterations per piece, so MH_04 gets far fewer per frame than in chunks. PSNR and ATE of part B are therefore not a fair comparison with Table I.
- The paper used an RTX A6000. We did not find a definition in the code that gives 24 to 30 GB. Is Table II measured on longer pieces, or with other settings than those in the repository?
- PyTorch 1.12.1 on this GPU: TF32 is off for matrix products and on for convolutions (the defaults).

## Reviewer note (2026-12-27)

- Counted or averaged again from the saved files with separate code: the number of Gaussians of all four runs, PSNR, MS-SSIM and LPIPS (451 and 321 images). All agree.
- Trajectories of MH_04 before loop closing, aligned with separate code: mean error 79.3 cm (baseline) and 66.6 cm (Pocket), as recorded; the 47.7 and 40.8 cm
  above are after loop closing and were not computed again.
- Test of the distortion coefficient, computed again: 9.7 cm and factor 1.050 as released, 2.5 cm and 1.008 with the value of EuRoC. It is one run of the baseline on 41 frames.
  The value -3.55590700e-05 was read in the `sensor.yaml` of the downloaded data.
- Ranking: with own random scores, no key of a tile other than tile 0 keeps any part of the score in single precision.
- Part B differs from the authors' schedule (one piece instead of chunks), and its 30 % memory limit was not reachable with this code. Its FAIL therefore says little about
  the paper's Table I; it does show that the memory saving of Table II does not follow from the released scripts as we ran them.
- The image must not be published (weights of SuperPoint, non-commercial rasteriser). The result is **partial**.

## Test of this branch (2026-12-27)

Same computer as the replication (RTX 3090), same data and weights. One container at a time with 3 CPUs and 24 GB of RAM; about 7 hours of GPU time. The V2_01_easy demo
(part A) was not repeated in full, because it had been finished on this computer the day before. All runs below are single runs.
The expectations were written before the runs. The criterion of part B is unchanged and its **FAIL stays**.

**Changes in `docker/` after the replication**: three options, all off by default. `CAM1_D4` (`prepare_euroc.py`) sets another 4th distortion coefficient of camera 1;
`--ate-only`, `--frames` and `--stages` (`run_pipeline.py`) run a part of the pipeline. They are in the branch of the pull request, not in the branch named in "How to reproduce".

### 1. MH_04_difficult with the coefficient of EuRoC

Only this value was changed (0.00025262 to -3.5559e-05); the right images and the IGEV depth were computed again. "One piece" is part B, "chunks" is the authors' schedule
(200 images per chunk; the last of the nine chunks holds a single frame). ATE is the mean error after loop closing. In the chunk runs the loops, which do not depend on the chunks, were taken from the one-piece run
with the same data and method. Pocket-SLAM uses ratio 0.4.

| MH_04_difficult | ATE cm, released value | ATE cm, EuRoC value | PSNR dB, released | PSNR dB, EuRoC value | paper: ATE, PSNR |
| --- | --- | --- | --- | --- | --- |
| baseline, one piece | 47.69 | 31.62 | 22.38 | 23.39 | 6, 30.72 |
| Pocket, one piece | 40.79 | 29.15 | 22.99 | 23.43 | 5, 30.55 |
| baseline, chunks | 32.42 | 13.20 | 29.25 | 29.91 | 6, 30.72 |
| Pocket, chunks | not run | 10.26 | not run | 29.25 | 5, 30.55 |

- We expected less than half of the old error in one piece if the coefficient were the main cause (below 24 and 20 cm). **This was not reached** (31.6 and 29.2 cm). In one piece the coefficient explains
  only a part of the error.
- In the authors' chunks the error falls from 32.4 to 13.2 cm (before loop closing from 141.0 to 93.7 cm). Seven of the eight long chunks have a smaller error; the last one is equal (4.3 and 4.4 cm).
- The 5 to 6 cm of the paper are **not reached** with either value. The limits of part B (8.5 and 7.25 cm) are not met in any run. We do not know what else differs.
- The image quality in chunks is 0.8 dB (baseline) and 1.3 dB (Pocket) below Table I. So the low PSNR of part B comes from our one-piece schedule.
- RMSE of the two chunk runs with the EuRoC value: 16.87 cm and 12.44 cm.

### 2. V2_01_easy with the coefficient of EuRoC

The README values are reached with the released coefficient. We ran only the two chunks with the largest scale error again (baseline, frames 200-400 and 400-600).

| | drift cm, released | drift cm, EuRoC value | ground truth / estimate, released | EuRoC value | PSNR dB before refinement, released | EuRoC value |
| --- | --- | --- | --- | --- | --- | --- |
| 200-400 | 6.8 | 5.0 | 1.058 | 1.042 | 25.49 | 26.03 |
| 400-600 | 4.5 | 3.2 | 1.052 | 1.035 | 27.33 | 28.12 |

So this sequence is affected too, but less. The final error after loop closing was not computed with the EuRoC value.

### 3. Exact ranking

Pocket-SLAM, ratio 0.7, first two chunks of V2_01_easy, before refinement. "Repeated" is the released order again and shows the variation between two runs.

| | Gaussians | PSNR dB | ATE RMSE cm (`splatam.py`) |
| --- | --- | --- | --- |
| 0-200, released / repeated / exact | 119,187 / 118,958 / 109,841 | 28.93 / 29.01 / 29.34 | 0.43 / 0.46 / 0.34 |
| 200-400, released / repeated / exact | 315,630 / 316,355 / 277,749 | 24.12 / 24.14 / 24.05 | 5.96 / 5.90 / 6.24 |

With the exact order 8 and 12 % fewer Gaussians remain. PSNR and trajectory error change little, and not in one direction. So the rounding has no large effect here, and we cannot say that the
change makes the results better. Other ratios, the MH sequences and the full pipeline were not tested with it.

### 4. Memory and speed

- With the EuRoC value the peak of Pocket-SLAM is 13.8 % lower than the baseline's in one piece (4.69 and 5.44 GB) and 8.6 % lower in chunks (3.13 and 3.43 GB). The paper has 60 %. **The limit of 30 % is missed again.**
- In one piece Pocket-SLAM needed 2881 s for odometry and mapping and the baseline 3784 s, so here it was faster (0.149 and 0.122 frames/s; paper 3.3 and 1.1). In chunks it was slower (3748 and 2961 s).
  No other job used the GPU, but other jobs used the CPU, more in the last run. These times do not decide the question of speed.

### 5. Calibration check

The value -3.5559e-05 is in the `sensor.yaml` of V2_01_easy and in the EuRoC settings file of ORB-SLAM2, from which the script takes the product of baseline and focal length ("Following ORB-SLAM2 config").
All other coefficients of both cameras agree with the `sensor.yaml`. The `sensor.yaml` of MH_04_difficult was not read: that sequence came from a rosbag without it. We found no setting in which 0.00025262 would be right.

### 6. Final test from a fresh clone

The image was built once without cache from this branch (about 10 minutes), and again from a fresh clone. The checks of the two finished sequences give the same output as before: PASS for V2_01_easy and FAIL for
MH_04_difficult. The default command, with `-e MINUTES=1` and the data prepared before, ran the first chunk of the baseline and stopped as intended (exit status 75): ATE RMSE 0.24 cm, PSNR 34.32 dB and
611,477 Gaussians, against 0.24 cm, 34.28 dB and 611,295 in the replication. The download of V2_01_easy and the complete part A were not repeated.
