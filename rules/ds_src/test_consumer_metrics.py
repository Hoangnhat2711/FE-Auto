#!/usr/bin/env python3
import os
import json
import argparse
from datetime import datetime
from glob import glob
from loguru import logger
from deepdiff import DeepDiff

# CONFIG
DEFAULT_DATASET_ROOT = "/ssd1/huannd/DS_test"
BASE_OUTPUT_DIR = "/ssd1/huannd/output_json"
METRICS_DIR_NAME = "metrics"
DEFAULT_FRAME_INTERVAL = 5
DIFF_DIR_NAME = "diff" 


# UTILS
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_json(path: str):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Cannot load JSON {path}: {e}")
        return None


# FRAME METRIC CALCULATION
def compute_frame_metrics(det_json: dict, interval: int):
    li_frame_id = det_json.get("li_frame_id", [])
    unique_frames = sorted(set(li_frame_id))

    output_frames = len(unique_frames)
    input_frames = det_json.get("num_frames", None)

    if input_frames is None or input_frames <= 0:
        return {
            "input_frames": input_frames,
            "output_frames": output_frames,
            "expected_output_frames": None,
            "frames_diff": None,
            "coverage_ratio": None,
            "missing_frames": [],
            "extra_frames": []
        }

    expected_ids = list(range(0, input_frames, interval + 1))
    expected_output = len(expected_ids)
    frames_diff = output_frames - expected_output

    set_expected = set(expected_ids)
    set_received = set(unique_frames)

    coverage = (
        len(set_expected & set_received) / len(set_expected) if expected_ids else None
    )

    missing = sorted(list(set_expected - set_received))
    extra = sorted(list(set_received - set_expected))

    return {
        "input_frames": input_frames,
        "output_frames": output_frames,
        "expected_output_frames": expected_output,
        "frames_diff": frames_diff,
        "coverage_ratio": coverage,
        "missing_frames": missing,
        "extra_frames": extra,
    }


# VERSION CREATION
def run_create_version(dataset_root, out_root, interval):
    version_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    version_dir = os.path.join(out_root, version_id)
    metrics_dir = os.path.join(out_root, METRICS_DIR_NAME, version_id)

    ensure_dir(version_dir)
    ensure_dir(metrics_dir)

    logger.info(f"=== CREATE MODE — VERSION {version_id} ===")

    json_files = glob(os.path.join(dataset_root, "**/*.json"), recursive=True)
    logger.info(f"Found {len(json_files)} JSON files.")

    for src_json in json_files:
        det_json = load_json(src_json)
        if det_json is None:
            continue

        rel = os.path.relpath(src_json, dataset_root)
        dest_json = os.path.join(version_dir, rel)

        ensure_dir(os.path.dirname(dest_json))

        # Copy JSON
        with open(dest_json, "w") as f:
            json.dump(det_json, f, indent=2)

        # Compute metric for this video
        metric = compute_frame_metrics(det_json, interval)

        metric_path = os.path.join(metrics_dir, rel.replace(".json", "_metric.json"))
        ensure_dir(os.path.dirname(metric_path))

        with open(metric_path, "w") as f:
            json.dump(metric, f, indent=2)

    logger.info(f"=== CREATE DONE. VERSION SAVED AT: {version_dir} ===")
    logger.info(f"Metrics saved under {metrics_dir}")

    return version_id


# DIFF MODE
def collect_json_files(root):
    mapping = {}
    for p in glob(os.path.join(root, "**/*.json"), recursive=True):
        rel = os.path.relpath(p, root)
        mapping[rel] = p
    return mapping


def run_diff_versions(path_a, path_b):
    logger.info("=== DIFF MODE ===")
    logger.info(f"VERSION A = {path_a}")
    logger.info(f"VERSION B = {path_b}")

    if not os.path.exists(path_a) or not os.path.exists(path_b):
        logger.error("One or both version paths do not exist!")
        return

    # NEW — create diff output folder
    diff_root = os.path.join(
        BASE_OUTPUT_DIR,
        DIFF_DIR_NAME,
        f"{os.path.basename(path_a)}_VS_{os.path.basename(path_b)}"
    )
    ensure_dir(diff_root)

    report_path = os.path.join(diff_root, "compare_report.txt")
    diff_json_path = os.path.join(diff_root, "compare_diff.json")

    files_a = collect_json_files(path_a)
    files_b = collect_json_files(path_b)

    common = sorted(set(files_a.keys()) & set(files_b.keys()))
    diff_full = {}

    same_cnt = 0
    diff_cnt = 0

    with open(report_path, "w") as report:
        report.write("=== COMPARE REPORT ===\n")
        report.write(f"VERSION A: {path_a}\n")
        report.write(f"VERSION B: {path_b}\n\n")

        for rel in common:
            j_a = load_json(files_a[rel])
            j_b = load_json(files_b[rel])

            if j_a is None or j_b is None:
                continue

            diff = DeepDiff(j_a, j_b, ignore_order=True)
            same = (len(diff) == 0)

            diff_full[rel] = {
                "same": same,
                "diff_details": diff if diff else {}
            }

            if same:
                same_cnt += 1
            else:
                diff_cnt += 1

            report.write(f"File: {rel}\n")
            report.write(f"  SAME: {same}\n")

            if not same:
                report.write("  DIFF KEYS:\n")
                for k in diff.keys():
                    report.write(f"    - {k}\n")

            report.write("\n")

        report.write("--------------------------------------------\n")
        report.write(f"TOTAL FILES: {len(common)}\n")
        report.write(f"SAME: {same_cnt}\n")
        report.write(f"DIFFERENT: {diff_cnt}\n")

    with open(diff_json_path, "w") as f:
        json.dump(diff_full, f, indent=2)

    logger.info(f"Saved diff → {diff_root}")


# MAIN
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["create", "diff"], required=True)
    parser.add_argument("--version_a", help="Path to version A")
    parser.add_argument("--version_b", help="Path to version B")
    args = parser.parse_args()

    if args.mode == "create":
        run_create_version(
            dataset_root=DEFAULT_DATASET_ROOT,
            out_root=BASE_OUTPUT_DIR,
            interval=DEFAULT_FRAME_INTERVAL
        )

    elif args.mode == "diff":
        if not args.version_a or not args.version_b:
            logger.error("Need --version_a and --version_b for DIFF mode")
            return
        run_diff_versions(args.version_a, args.version_b)


if __name__ == "__main__":
    main()
