import os
import sys
import json
import yaml
from glob import glob
from os import path as osp
from concurrent.futures import ProcessPoolExecutor, as_completed

from loguru import logger
from tqdm import tqdm
from datetime import datetime
from pathlib import Path
import subprocess
import pandas as pd
import cv2

from rules.report.compare_reports import generate_comparison_dashboard
from rules.report.generate_report import generate_analysis_reports


def compress_video(input_path):
    """
    Compress video file using ffmpeg with H.264 codec.

    Args:
        input_path: Path to the input video file

    Returns:
        0 on success
    """
    if "_compressed.mp4" in input_path:
        return 0

    base = os.path.splitext(input_path)[0]
    output_path = f"{base}_compressed.mp4"

    print(f"🔄 Compressing: {os.path.basename(input_path)} → {os.path.basename(output_path)}")

    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-vcodec", "libx264", "-crf", "28", "-preset", "fast",
        "-acodec", "aac",
        output_path
    ]

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    if result.returncode == 0 and os.path.exists(output_path):
        print(f"✅ Completed: {output_path}")
        os.remove(input_path)
    else:
        print(f"❌ Error compressing: {input_path}")
        print(result.stderr.decode())

    return 0

def visualize_bbox_from_json(detections, video_path, output_path):
    print(f"Viz video {video_path}")
    # exit()
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_output = osp.join(output_path, "viz_" + osp.basename(video_path))
    out = cv2.VideoWriter(video_output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_dict = {}
    keep_frame = 12
    if "PL03" in video_path:
        keep_frame = 10000
    count_frame_bbox = 0

    for obj in detections:
        fid = obj.frame_id
        if fid not in frame_dict:
            frame_dict[fid] = []
        frame_dict[fid].append(obj)

    last_bboxes = []  # lưu bbox của frame trước
    frame_idx = 0
    is_start = False

    while True:
        ret = cap.grab() 
        if not ret:
            break
        frame_idx += 1

        if frame_idx in frame_dict:
            count_frame_bbox = 0
            last_bboxes = frame_dict[frame_idx]
            is_start = True
        else:
            count_frame_bbox += 1
        
        if is_start and count_frame_bbox < keep_frame:
            ret, frame = cap.retrieve()
            for obj in last_bboxes:
                x1, y1, x2, y2 = obj.bbox
                class_name = obj.class_name
                track_id = obj.track_id
                conf = obj.confidence

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame, f"{class_name} {conf:.2f} ID:{track_id}",
                            (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            out.write(frame)

    cap.release()
    out.release()
    compress_video(video_output)
    return 0 


def load_detections_from_json(video_path, output_dir="cache_json"):
    """
    Load cached detections from JSON file.

    Args:
        video_path: Path to the video file
        output_dir: Directory containing cached detection JSON files

    Returns:
        Dictionary of detections or None if not found
    """
    json_name = osp.splitext(osp.basename(video_path))[0] + "_detections.json"
    json_path = osp.join(output_dir, json_name)

    if osp.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    logger.warning(f"No cache found for {video_path}")
    return None


def read_excel_to_dict_by_folder(file_path):
    """
    Read Excel file and convert to dictionary indexed by folder name.

    Args:
        file_path: Path to the Excel file

    Returns:
        Dictionary mapping folder names to their event information
    """
    df = pd.read_excel(file_path, dtype=str)
    records = df.to_dict(orient='records')

    folder_dict = {}
    for record in records:
        folder_name = record.get('Folder name ', '').strip().replace("/", "")
        folder_dict[folder_name] = record

    return folder_dict


def copy_folder_structure(src_root, dst_root):
    """
    Copy entire contents from source to destination, preserving folder structure.

    Args:
        src_root: Source directory path
        dst_root: Destination directory path
    """
    rule_cam_event_code = "/".join(src_root.split("/")[-3:])
    dst_root = osp.join(dst_root, rule_cam_event_code)
    src_root = osp.join(src_root, "*")
    os.makedirs(dst_root, exist_ok=True)

    os.system(f"cp {src_root} {dst_root}")

    logger.info(f"✅ Copy completed from:\n{src_root}\n➡️  to\n{dst_root}")

def create_init_rule(rules):
    """
    Create __init__.py files for specified rule controllers.

    Args:
        rules: List of rule names to initialize
    """
    rules = [rule.lower() for rule in rules]
    controller_dir = "./cloud_app/internal/controller"

    for rule_name in os.listdir(controller_dir):
        if "base" in rule_name or rule_name not in rules:
            continue

        rule_path = os.path.join(controller_dir, rule_name)
        if not os.path.isdir(rule_path):
            continue

        init_path = os.path.join(rule_path, "__init__.py")
        content = '''
from .camera import Camera
from .detection import Detection
from .track import Track
'''
        with open(init_path, "w") as f:
            f.write(content)

        print(f"✅ Created {init_path}")


def replace_time_condition():
    """
    Replace time condition in PL03 camera configuration for testing.
    Modifies time threshold from 120 to 1 second for faster testing.
    """
    file_path = "./cloud_app/internal/controller/pl03/camera.py"
    file = Path(file_path)

    if not file.exists():
        print(f"[ERROR] File not found: {file_path}")
        return

    text = file.read_text(encoding="utf-8")
    new_text = text.replace("if time_d > 120:", "if time_d > 1:")

    if new_text != text:
        file.write_text(new_text, encoding="utf-8")
        print(f"[OK] Updated condition in {file_path}")
    else:
        print(f"[INFO] No matching line found in {file_path}")


def copy_repo(repo_path):
    """
    Copy repository files to current directory for testing.

    Args:
        repo_path: Path to the source repository
    """
    copy_cmd = f"cp -r {repo_path}/cloud_app ./"
    result = os.system(copy_cmd)

    if result != 0:
        print(f"FAIL: {copy_cmd}")
    else:
        print("SUCCESS: cloud_app copied")

    config_cmd = "cp ./rules/src/config_run_test.py ./cloud_app/common/config.py"
    result = os.system(config_cmd)

    if result != 0:
        print(f"FAIL: {config_cmd}")
    else:
        print("SUCCESS: config.py copied")

    replace_time_condition()

def process_video(folder_path, config, output_folder, event_info, rule_name, name_det, is_visualize):
    """
    Process video folder to detect events and classify results.

    Args:
        folder_path: Path to folder containing video and detection files
        config: Configuration dictionary for rules
        output_folder: Directory to save results
        event_info: Dictionary containing event label information
        is_visualize: Boolean flag to enable visualization

    Returns:
        Event information dictionary if event detected, 0 otherwise
    """
    try:
        module = __import__(
            f"cloud_app.internal.controller.{rule_name.lower()}",
            fromlist=["Camera", "Track", "Detection"]
        )
        Camera, Detection = module.Camera, module.Detection
    except ImportError as e:
        logger.error(f"Rule {rule_name} not found: {e}")
        sys.exit(1)


    camera_id = folder_path.split("/")[-2]
    event_id = folder_path.split("/")[-1]
    event_status = event_info[event_id]["Provider AI result"]

    if camera_id not in config:
        logger.error(f"No config found for camera: {camera_id}")
        return 0

    camera_config = config[camera_id]
    camera = Camera(camera_id, camera_config)

    videos = glob(osp.join(folder_path, "*.mp4"))
    videos = [video for video in videos if "event" not in osp.basename(video)]
    
    videos.sort()

    for video_path in videos:
        video_name = os.path.basename(video_path).split(".")[0]
        parent_dir = os.path.dirname(video_path)

        # json_name = osp.splitext(video_name)[0] + "_detections.json"
        json_name = osp.splitext(video_name)[0] + f"_{name_det}.json"
        json_path = osp.join(parent_dir, json_name)

        distance = {"distance":10, "iou_val":0}
        if not osp.exists(json_path):
            logger.error(f"JSON file not found for {video_path} with {json_path}")
            continue

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if not content:
                    logger.error(f"❌ JSON file empty: {json_path}")
                    continue
                json_data = json.loads(content)
        except json.JSONDecodeError as e:
            logger.error(f"❌ Invalid JSON at {json_path}: {e}")
            continue

        if not json_data:
            continue

        detections = json_data["detections"]
        # video_path = json_data["video_path"]

        frame_detections_map = {}
        max_frame_id = 0
        min_frame_id = 99999

        for detection in detections:
            frame_id = detection["frame_id"]
            max_frame_id = max(max_frame_id, frame_id)
            min_frame_id = min(min_frame_id, frame_id)

            formatted_detection = {
                "xyxy": detection["bbox"],
                "confidence": detection["confidence"],
                "class_id": detection["class_id"],
                "class_name": detection["class_name"],
                "frame_id": detection["frame_id"],
                "cam_id": camera_id,
                "detect_time": detection["frame_id"],
                "push_time": datetime.now().strftime("%d/%m/%y %H:%M:%S"),
                "video_url": video_path,
                "extra_information": {
                    "startTime": osp.basename(video_path)[:-4]
                }
            }
            frame_detections_map.setdefault(frame_id, []).append(formatted_detection)

        import time

        for frame_id in range(min_frame_id, max_frame_id, 6):

            t0 = time.perf_counter()  # START FRAME

            # --------------------------------------------------------------
            # 1. Lấy detection của frame
            # --------------------------------------------------------------
            detection_data = frame_detections_map.get(frame_id, [])
            filtered_detections = [
                Detection(
                    msg=det,
                    frame_id=frame_id,
                    cam_id=camera_id,
                    video_url=video_path,
                    extra_information={"startTime": osp.basename(video_path)[:-7]},
                )
                for det in detection_data
                if det["class_name"] in camera_config["target_class"]
            ]
            t1 = time.perf_counter()

            # --------------------------------------------------------------
            # 2. Update Tracks
            # --------------------------------------------------------------
            camera.extra_information = {"startTime": osp.basename(video_path)[:-7]}
            try:
                camera.update_tracks(
                    detections=filtered_detections,
                    frame_id=frame_id,
                    frame=None,
                    testing=False
                )
            except ValueError as e:
                logger.error(f"Error: {e}")
                continue
            t2 = time.perf_counter()

            # --------------------------------------------------------------
            # 3. Event checking
            # --------------------------------------------------------------
            event_detections, event_confidences, frame = camera.event_checking(
                frame_id=frame_id,
                frame=None
            )
            t3 = time.perf_counter()

            if frame is None:
                frame = {}
            if "distance" in frame:
                if frame["distance"] < distance["distance"]:
                    distance = frame
            t4 = time.perf_counter()

            # --------------------------------------------------------------
            # 4. Nếu có event
            # --------------------------------------------------------------
            if len(event_detections):
                
                # Build metrics
                if is_visualize:
                    rule_cam_event_code = folder_path.split("/")[-3:]
                    if "PL03" in rule_cam_event_code[0]:
                        event_detections = [event_detections]
                    result_metric = "False_Positive"
                    if event_status == "Approve":
                        result_metric = "True_Positive"
                    rule_cam_event_code[1:1] = [result_metric]
                    rule_cam_event_code = "/".join(rule_cam_event_code)

                    # Create output folder
                    output_path = osp.join(output_folder, rule_cam_event_code)
                    os.makedirs(output_path, exist_ok=True)

                    # Save event JSON
                    saved_detections = [det.to_dict() for det in event_detections[0]]
                    event_json_path = osp.join(output_path, f"{video_name}_event.json")
                    with open(event_json_path, "w", encoding="utf-8") as f:
                        json.dump(saved_detections, f, ensure_ascii=False, indent=4)
                    t5 = time.perf_counter()

                    # Visualization (slow)
                    visualize_bbox_from_json(event_detections[0], video_path, output_path)
                    t6 = time.perf_counter()

                    logger.info(f"[TRACKDISTANCE] {distance} {result_metric}")

                    # ----------------------------------------------------------
                    # LOG TIME FOR THIS FRAME
                    # ----------------------------------------------------------
                    logger.info(
                        f"[PROFILE FRAME {frame_id}] "
                        f"det_load={ (t1-t0)*1000:.2f}ms | "
                        f"track={ (t2-t1)*1000:.2f}ms | "
                        f"event={ (t3-t2)*1000:.2f}ms | "
                        f"distance={ (t4-t3)*1000:.2f}ms | "
                        f"save_json={ (t5-t4)*1000:.2f}ms | "
                        f"visualize={ (t6-t5)*1000:.2f}ms | "
                        f"TOTAL={ (t6-t0)*1000:.2f}ms"
                    )

                return event_info[event_id]

    # --------------------------------------------------------------
    # LOG TIME EVEN IF NO EVENT
    # --------------------------------------------------------------
    # t_end = time.perf_counter()
    # logger.info(
    #     f"[PROFILE FRAME {frame_id}] "
    #     f"det_load={ (t1-t0)*1000:.2f}ms | "
    #     f"track={ (t2-t1)*1000:.2f}ms | "
    #     f"event={ (t3-t2)*1000:.2f}ms | "
    #     f"distance={ (t4-t3)*1000:.2f}ms | "
    #     f"TOTAL={ (t_end-t0)*1000:.2f}ms"
    # )


    rule_cam_event_code = folder_path.split("/")[-3:]

    result_metric = "True_Negative"
    if event_status == "Approve":
        result_metric = "False_Negative"
    
    # logger.info(f"[TRACKDISTANCE] {distance} {result_metric} {videos[0]}")
    

    rule_cam_event_code[1:1] = [result_metric]
    rule_cam_event_code = "/".join(rule_cam_event_code)

    output_path = osp.join(output_folder, rule_cam_event_code)
    os.makedirs(output_path, exist_ok=True)
    source_files = osp.join(folder_path, "*")
    os.system(f"cp {source_files} {output_path}")

    return 0

def rules_run(config):
    # Load YAML configuration
    with open(config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    video_folder = cfg["VIDEO_DIR"]
    rules_names = cfg["RULE_NAME"]
    rules_config_dir = cfg["RULES_CONFIG_DIR"]
    output_folder = cfg["OUTPUT_DIR"]
    project_name = cfg["PROJECT_NAME"]
    repo_path = cfg["REPO_PATH"]
    max_workers = min(64, cfg["MAX_WORKERS"])
    is_visualize = cfg["ENABLE_VISUALIZATION"]
    event_labeled_file = cfg["EVENT_LABEL_FILE"]
    camera_code = cfg["CAMERA_CODE"]
    re_detect = cfg["RE_DETECT"]

    name_det = "detections"
    if re_detect:
        name_det = project_name

    # Read event labels from Excel file
    event_info = read_excel_to_dict_by_folder(event_labeled_file)

    # Copy repository to current folder for testing
    copy_repo(repo_path)
    logger.disable("cloud_app.internal.controller.base")
    logger.disable("cloud_app.internal.controller.pl03.camera")

    output_folder = osp.join(output_folder,project_name)
    os.makedirs(output_folder, exist_ok=True)
    rule_names = [rule.strip() for rule in rules_names.split(',')]

    # Load rule configurations from JSON files
    configs = {}
    configs_path = {}
    for config_file_path in glob(osp.join(rules_config_dir, "*.json")):
        with open(config_file_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)
        config_name = osp.basename(config_file_path).replace(".json", "")
        configs[config_name] = config_data
        configs_path[config_name] = config_file_path

    # Get list of event folders and processed videos
    event_folders = glob(osp.join(video_folder, "*/*/*"))
    json_files = glob(video_folder + "*/*/*/*.json")

    processed_videos = []
    for json_path in json_files:
        json_name = json_path.split("/")[-2]
        processed_videos.append(json_name)
    
    # Filter event folders that have detection JSON files
    event_folders_with_detections = []
    for event_folder in event_folders:
        video_name = osp.basename(event_folder)
        if video_name not in processed_videos:
            continue
        if camera_code.lower().strip() != "all" and camera_code.strip() not in event_folder:
            continue
        event_folders_with_detections.append(event_folder)

    create_init_rule(rule_names)

    for rule_name in rule_names:
        # Filter event folders for current rule
        rule_event_folders = [
            folder for folder in event_folders_with_detections
            if rule_name in folder
        ]
        rule_event_folders = [
            folder for folder in rule_event_folders
            if osp.basename(folder) in event_info
        ]
        print("Current working directory:", os.getcwd())

        try:
            module = __import__(
                f"cloud_app.internal.controller.{rule_name.lower()}",
                fromlist=["Camera", "Track", "Detection"]
            )
            Camera, Detection = module.Camera, module.Detection
        except ImportError as e:
            logger.error(f"Rule {rule_name} not found: {e}")
            sys.exit(1)

        results = []



        for row in tqdm(rule_event_folders):
            process_video(row, configs[rule_name], output_folder, event_info, rule_name, name_det, is_visualize)

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    process_video,
                    folder,
                    configs[rule_name],
                    output_folder,
                    event_info,
                    rule_name,
                    name_det,
                    is_visualize
                ): folder
                for folder in rule_event_folders
            }

            for future in tqdm(as_completed(futures), total=len(futures)):
                try:
                    result = future.result()
                    if result:
                        results.append(result)
                except Exception as e:
                    logger.error(f"Error processing video: {e}")

        # Prepare results for Excel export
        results_data = []
        for idx, result in enumerate(results):
            results_data.append({
                'ID': idx + 1,
                'Camera name': result['Camera name'],
                'Folder name ': result['Folder name '],
                'Video name': result['Video name'],
                'Event Type': result['Event Type'],
                'Provider AI result': result["Provider AI result"],
                'Reason': result["Reason"]
            })

        # Save input and output Excel files
        rule_output_dir = osp.join(output_folder, rule_name)
        os.makedirs(rule_output_dir, exist_ok=True)

        input_excel_path = osp.join(rule_output_dir, "Input_" + osp.basename(event_labeled_file))
        os.system(f"cp {event_labeled_file} {input_excel_path}")

        output_excel_path = osp.join(rule_output_dir, "Output_" + osp.basename(event_labeled_file))
        results_df = pd.DataFrame(results_data)
        results_df = results_df.sort_values(['Event Type', 'Camera name', 'ID'])
        results_df['ID'] = range(1, len(results_df) + 1)
        results_df.to_excel(output_excel_path, index=False, engine='openpyxl')

        # Copy rule configuration to output directory
        src_path = osp.join(rule_output_dir, "src_input")
        os.makedirs(src_path, exist_ok=True)

        os.system(f"cp {configs_path[rule_name]} {src_path}")
        os.system(f"cp -r {repo_path}/cloud_app {src_path}")


        # Generate analysis reports for input data
        generate_analysis_reports(
            excel_file_path=input_excel_path,
            output_path=rule_output_dir,
            event_type=rule_name
        )

        # Generate analysis reports for output data
        generate_analysis_reports(
            excel_file_path=output_excel_path,
            output_path=rule_output_dir,
            event_type=rule_name
        )

        # Generate comparison dashboard
        generate_comparison_dashboard(
            excel_file_before=input_excel_path,
            excel_file_after=output_excel_path,
            event_type=rule_name,
            output_path=rule_output_dir
        )

        logger.info(f"✅ Done! {len(results)} / {len(rule_event_folders)} events processed.")
