#!/usr/bin/env python3
import json
import argparse
import time
import subprocess
from kafka import KafkaProducer, KafkaConsumer
from datetime import datetime, timedelta
from loguru import logger
from glob import glob
import os
from rules.ds_src.cal_mAP_multi import compute_map_multiple_videos


def get_total_frames_estimate(video_path: str) -> int:
    try:
        cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=avg_frame_rate,r_frame_rate",
            "-show_entries", "format=duration",
            "-of", "default=nokey=1:noprint_wrappers=1",
            video_path
        ]

        lines = subprocess.check_output(cmd).decode().splitlines()

        # format.duration luôn là dòng cuối
        duration = float(lines[-1])

        # ưu tiên avg_frame_rate, fallback sang r_frame_rate
        fps = None
        for line in lines[:-1]:
            if "/" in line:
                num, den = line.split("/")
                if float(den) > 0:
                    fps = float(num) / float(den)
                    break

        if fps is None:
            raise ValueError("Cannot determine FPS")

        return int(duration * fps)

    except Exception as e:
        print(f"[ERROR] get_total_frames_estimate failed: {e}")
        return -1

def send_job(producer, topic, video_path, camera_code="cam_01", duration=10):
    
    now = datetime.utcnow()
    start = now.isoformat() + "Z"
    end = (now + timedelta(seconds=duration)).isoformat() + "Z"

    message = {
        "path": video_path,
        "cameraCode": camera_code,
        "recordingId":time.time(),
        "startTime": start,
        "duration": 180.002,
        "endTime": end,
        "modelTopics": ["ds_par", "ds_warehouse"]  
    }

    producer.send(topic, value=message)
    producer.flush()
    logger.info(f"Sent DVR job to topic '{topic}': {message}")
    return message 

def consumer_bbox(msg, det_dict):
    video_recevied = []
    try:
        data = msg.value
        det = data.get('detections', [])
        cam_id = data.get('cam_id', 'N/A')
        frame_id = data.get('frame_id', 'N/A')
        if len(det):
            video_url = det[0].get('video_url', 'N/A').replace("file://","")
            video_recevied.append(video_url)
            new_det = []
            for d in det:
                tmp_dict = {
                    "frame_id": frame_id,
                    "bbox": d.get('xyxy', []),
                    "confidence": d.get('confidence', 0.0),
                    "class_id": d.get('class_id', -1),
                    "class_name": d.get('class_name', 'N/A'),
                }
                new_det.append(tmp_dict)

            if video_url not in det_dict:
                num_frames = get_total_frames_estimate(video_url)
                det_dict[video_url] = {
                    "video_path": video_url,
                    "li_frame_id": [frame_id],
                    "cam_id": cam_id,
                    "num_frames": num_frames,
                    "detections": new_det,
                }
            else:
                det_dict[video_url]["detections"].extend(new_det)
                det_dict[video_url]["li_frame_id"].append(frame_id)  
    except Exception as e:
        print("Decode error:", e)

    return det_dict, video_recevied

def save_detection(video_url, val, project_name):
    # project_name = "check"
    output_json = video_url.replace(".mp4",f"_{project_name}.json")
    # print(f"Saved {output_json}")
    with open(output_json, "w") as f:
        json.dump(val, f, indent=2)


def consumer(message_sent, project_name):
    start_time = time.time()
    logger.info(f"Waiting results for {len(message_sent)} message.")
    
    res = {}
    map_videoURL_recordID = {}
    for msg in message_sent:
        v_p = msg["path"]
        recordingId = msg["recordingId"]

        logger.info(f"Get number of frames of {v_p} video recordID {recordingId}")
        n_frames = get_total_frames_estimate(msg["path"])
        res[recordingId] = {
            "video_url": msg["path"],
            "time_done": 0
        }
        map_videoURL_recordID[msg["path"]] = recordingId

    consumer = KafkaConsumer(
        bootstrap_servers="kafka:9092",
        auto_offset_reset="latest",
        enable_auto_commit=True,
        group_id="group1_test14",
        value_deserializer=lambda m: json.loads(m.decode("utf-8"))
    )

    consumer.subscribe([
        "emagic.warehouse",
        "inference-output"
    ])

    cnt = 0
    time_pull_start = time.time()
    
    for key, val in res.items():
        res[key]["time_done"] = time.time()

    det_dict = {}

    break_time = time.time()

    li_done = []
    while True:
        records = consumer.poll(timeout_ms=1000)

        for tp, msgs in records.items():
            if not msgs:
                continue

            logger.info(f"Processing {len(msgs)} messages from {tp.topic}")

            for msg in msgs:
                
                topic = msg.topic
                data = msg.value

                if topic == "emagic.warehouse":
                    det_dict, vs = consumer_bbox(msg, det_dict)
                    for v in vs:
                        if v not in map_videoURL_recordID:
                            continue
                        id_video_url = map_videoURL_recordID[v]
                        res[id_video_url]["time_done"] = time.time()
                    break_time = time.time()

                elif topic == "inference-output":
                    recordingId_done = data["recordingId"]
                    li_done.append(recordingId_done)
        
        _ = time.time() - break_time
        if _ > 10:
            logger.debug(f"Return with time is {_}s")
            break


    for recordingId_done in li_done:
        if recordingId_done not in res:
            continue
        video_url = res[recordingId_done]['video_url']
        if video_url in det_dict:
            logger.info(f"Saving detection for {video_url} video.")
            save_detection(video_url, det_dict[video_url], project_name)
            del det_dict[video_url]
            if not len(det_dict):
                logger.success(f"Get all detection of videos from DS.")
                return

         

        # check_time = time.time()
        # for key, val in res.items():
        #     waiting_time = check_time - val["time_done"]
        #     if waiting_time > 20:
        #         video_url = val["video_url"]
        #         logger.info(f"Saving detection for {video_url} video.")
        #         if video_url in det_dict:
        #             save_detection(video_url, det_dict[video_url])
        #             del det_dict[video_url]
        #             if not len(det_dict):
        #                 logger.success(f"Get all detection of videos from DS.")
        #                 return

       

        time.sleep(1 / 25)

def cal_map(project_name):

    base_dir = "/hdd1/thinhnv/DS_test_mAP/"
    video_configs = []
    for video_folder in glob(os.path.join(base_dir, "*/")):
        video_name = os.path.basename(video_folder.rstrip("/"))
        json_files = glob(os.path.join(video_folder, f"*_{project_name}.json"))
        label_folder = os.path.join(video_folder, "labels/")
        
        if len(json_files) > 0 and os.path.exists(label_folder):
            video_configs.append({
                "name": video_name,
                "json_file": json_files[0],  # Lấy file json đầu tiên
                "label_folder": label_folder
            })
    
    # Chạy tính mAP cho nhiều video
    results = compute_map_multiple_videos(
        video_configs=video_configs,
        output_dir="./map_results",
        img_w=1920,
        img_h=1080
    )

def deepstream_run(broker, topic, folder_path, project_name):
    try:
        producer = KafkaProducer(
            bootstrap_servers=broker,
            value_serializer=lambda v: json.dumps(v).encode("utf-8")
        )
        logger.info(f"Kafka Producer connected to broker: {broker} with topic: {topic}")
    except Exception as e:
        logger.error(f"Failed to connect to Kafka broker: {e}")
        producer = None
        return

    camera_folders = glob(folder_path + "/*")
    camera_video = {}
    idx_sent = {}

    # for cam_folder in camera_folder:
    #     video_dir = os.path.join(cam_folder + "*/*.mp4")
    #     video_files = glob(video_dir)
    #     camera_video[cam_folder.split("/")[-1]] = video_files
    #     idx_sent[cam_folder.split("/")[-1]] = 0
    
    for cam_folder in camera_folders:
        cam_id = os.path.basename(cam_folder.rstrip("/"))

        video_files = glob(
            os.path.join(cam_folder, "**", "*.mp4"),
            recursive=True
        )

        camera_video[cam_id] = sorted(video_files)
        idx_sent[cam_id] = 0

    # for camera, videos in camera_video.items():
    #     logger.ìn

    while True:
        n_sent = 0
        message_sent = []
        for camera, videos in camera_video.items():
            if idx_sent[camera] >= len(videos):
                logger.info(f"All videos for camera {camera} have been sent.")
                continue

            video_path = videos[idx_sent[camera]]
            message = send_job(producer, topic, video_path, camera_code=camera, duration=180)
            message_sent.append(message)
            idx_sent[camera] += 1
            n_sent += 1
            time.sleep(1/100)
            if n_sent >= 30:
                break
        logger.success(f"Sent {n_sent} jobs in this cycle. And sum sent: {sum(idx_sent.values())} jobs.")
        # time.sleep(2)
    
        if n_sent == 0:
            logger.info("All videos from all cameras have been sent. Exiting.")
            break
        consumer(message_sent, project_name)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_name", default="test_full")
    parser.add_argument("--broker", default="kafka:9092", help="Kafka bootstrap server")
    parser.add_argument("--topic", default="inference-input", help="Kafka topic to send DVR jobs to")
    parser.add_argument("--folder", default="/hdd1/thinhnv/evidence_raw_video_cut_h265/HM07")
    # parser.add_argument("--folder", default="/ssd1/thinhnv/DS_data_test/datasets")
    args = parser.parse_args()

    #cal mAP for deepstream
    # main(args.broker, args.topic, "/hdd1/thinhnv/DS_test_mAP", args.project_name)
    # cal_map(args.project_name)
    main(args.broker, args.topic, args.folder, args.project_name)