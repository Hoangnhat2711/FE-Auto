import os, yaml, argparse
from glob import glob
from tqdm import tqdm 
from os import path as osp
from loguru import logger

from rules.ds_src.send_kafka_to_DS import deepstream_run
from rules.ds_src.sum_frames import analyze_folder, print_report
from rules.ds_src.cal_mAP_multi import compute_map_multiple_videos
from rules.simluation_rules import rules_run

def check_video_rule_dir(video_dir: str, rule_name: str) -> bool:
    """
    Check existence of:
    1. video_dir
    2. video_dir/rule_name

    Returns:
        True if both exist
        False otherwise
    """
    if not video_dir:
        logger.debug("❌ video_dir is empty")
        return False

    if not os.path.isdir(video_dir):
        logger.debug(f"❌ video_dir not found: {video_dir}")
        return False

    if rule_name != 'all':
        rule_dir = os.path.join(video_dir, rule_name)
        if not os.path.isdir(rule_dir):
            logger.debug(f"❌ rule_dir not found: {rule_dir}")
            return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run rule testing with YAML configuration")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

    re_detect = cfg["RE_DETECT"]
    video_dir = cfg["VIDEO_DIR"]
    rule_name = cfg["RULE_NAME"]
    project_name = cfg["PROJECT_NAME"]
    output_dir = cfg["OUTPUT_DIR"]
    cal_map = cfg["CAL_MAP"]
    video_labeled = cfg["VIDEO_WITH_BBOX_LABEL"]
    camera_code = cfg["CAMERA_CODE"]

    #kafka
    kafka_topic_output = cfg["KAFKA_TOPIC_NOTI"]
    kafka_topic_input = cfg["KAFKA_TOPIC_DVR"]
    kafka_broker = cfg["KAFKA_BROKER"]

    save_dir = osp.join(output_dir, project_name)


    if not check_video_rule_dir(video_dir, rule_name):
        sys.exit()
    
    if re_detect:
        folder_path = osp.join(video_dir, rule_name)
        if camera_code != 'all':
            folder_path = osp.join(folder_path, camera_code)

        deepstream_run(kafka_broker, kafka_topic_input, folder_path, project_name)

        save_report_ds = osp.join(save_dir, "deepstream_reports")
        os.makedirs(save_report_ds, exist_ok=True)

        reports, summary = analyze_folder(folder_path, project_name)
        print_report(reports, summary, save_report_ds)
    
    if cal_map:
        # deepstream_run(kafka_broker, kafka_topic_input, video_labeled, project_name)
        
        li_video = glob(
            os.path.join(video_labeled, f"**/*.mp4"),
            recursive=True
        )
        logger.info(li_video)
        video_configs = []
        for video_path in li_video[:5]:
            video_name = osp.dirname(video_path)
            json_files = video_path.replace(".mp4",f"_{project_name}.json")
            label_folder = osp.join(video_name, "labels/")
            if osp.exists(json_files) and osp.exists(label_folder):
                video_configs.append({
                    "name": video_name,
                    "json_file": json_files,  # Lấy file json đầu tiên
                    "label_folder": label_folder
                })

        save_report_ds = osp.join(save_dir, "deepstream_reports")
        os.makedirs(save_report_ds, exist_ok=True)
        # Chạy tính mAP cho nhiều video
        results = compute_map_multiple_videos(
            video_configs=video_configs,
            output_dir=save_report_ds,
            img_w=1920,
            img_h=1080
        )


    rules_run(args.config)