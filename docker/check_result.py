#!/usr/bin/env python3
"""Compare one finished sequence with the numbers of the authors and print PASS or FAIL.

V2_01_easy: table of the README (mean ATE in cm, PSNR in dB). MH sequences: Tables I and II of the
paper (ATE in cm, rounded there to 1 cm; PSNR in dB; peak memory in GB).
usage: python3 check_result.py <work copy> <sequence>
"""
import json
import pathlib
import sys

from measure import measure

REFERENCE = {  # (ATE, PSNR, peak memory) of the baseline and of Pocket-SLAM
    "V2_01_easy": ((6.64, 32.50, None), (6.38, 32.04, None)),
    "MH_01_easy": ((5, 31.23, 24.2), (5, 31.05, 9.6)),
    "MH_02_easy": ((2, 33.31, 21.4), (3, 32.45, 8.4)),
    "MH_03_medium": ((8, 30.26, 25.6), (8, 30.28, 10.2)),
    "MH_04_difficult": ((6, 30.72, 30.2), (5, 30.55, 12.1)),
    "MH_05_difficult": ((11, 28.54, 25.6), (13, 28.33, 10.2)),
}
ATE_FACTOR, ATE_MARGIN = 1.25, 1.0  # ATE at most 1.25 times the reference plus 1 cm
PSNR_MARGIN = 1.0      # V2: at most 1 dB below the README; MH: Pocket at most 1 dB below baseline
GAUSSIANS_CUT = 0.20   # V2: at least 20 % fewer Gaussians
MEMORY_CUT = 0.30      # MH: peak memory of the SLAM run at least 30 % lower (paper: about 60 %)


def main():
    """Print the table and the result."""
    root, scene = pathlib.Path(sys.argv[1]), sys.argv[2]
    ours = {name: measure(root, name) for name in ("baseline", "pocket")}
    (root / "results/measured.json").write_text(json.dumps(ours, indent=1), encoding="utf-8")
    base, pocket = ours["baseline"], ours["pocket"]
    print(f"[demo] {scene}: ours (reference)")
    checks = {}
    for name, (ate, psnr, memory) in zip(ours, REFERENCE[scene]):
        got = ours[name]
        print(f"[demo] {name:8s} ATE mean {got['ate_mean_cm']:.2f} cm, RMSE "
              f"{got['ate_rmse_cm']:.2f} cm ({ate}); PSNR {got['psnr']:.2f} dB ({psnr}); MS-SSIM "
              f"{got['ms_ssim']:.3f}; LPIPS {got['lpips']:.3f}; peak memory "
              f"{got['splatam_peak_allocated_gb']:.2f} GB ({memory}); Gaussians "
              f"{got['gaussians_total']}; {got['fps']:.2f} frames/s")
        checks[f"ATE {name}"] = got["ate_mean_cm"] <= ATE_FACTOR * ate + ATE_MARGIN
        if scene.startswith("V"):
            checks[f"PSNR {name}"] = got["psnr"] >= psnr - PSNR_MARGIN
    memory_cut = 1 - pocket["splatam_peak_allocated_gb"] / base["splatam_peak_allocated_gb"]
    fewer = 1 - pocket["gaussians_total"] / base["gaussians_total"]
    print(f"[demo] Pocket-SLAM: peak memory {100 * memory_cut:.1f} % lower, "
          f"{100 * fewer:.1f} % fewer Gaussians")
    if scene.startswith("V"):
        checks["fewer Gaussians"] = fewer >= GAUSSIANS_CUT
    else:
        checks["memory"] = memory_cut >= MEMORY_CUT
        checks["PSNR pocket against baseline"] = pocket["psnr"] >= base["psnr"] - PSNR_MARGIN
    for name, good in checks.items():
        print(f"[demo]   {name}: {'ok' if good else 'NOT ok'}")
    passed = all(checks.values())
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
