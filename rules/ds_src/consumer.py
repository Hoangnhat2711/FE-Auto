from kafka import KafkaConsumer
import json
import time
import subprocess
import argparse

# LẤY SỐ LƯỢNG FRAME BẰNG FFPROBE
def get_total_frames(video_path: str) -> int:
    """Đếm số frame gốc của video bằng ffprobe (FFdrop style)."""
    print(f"Get number of frames in {video_path}")
    try:
        cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-count_frames",
            "-show_entries", "stream=nb_read_frames",
            "-of", "default=nokey=1:noprint_wrappers=1",
            video_path
        ]
        output = subprocess.check_output(cmd).decode().strip()
        return int(output)
    except Exception as e:
        print(f"[FFPROBE ERROR] Cannot count frames for {video_path}: {e}")
        return -1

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
        
def main(project_name):
    consumer = KafkaConsumer(
        "emagic.warehouse",
        bootstrap_servers="kafka:9092",
        auto_offset_reset="latest",
        enable_auto_commit=True,          
        group_id="group1_test14",
        value_deserializer=lambda m: json.loads(m.decode('utf-8'))
    )

    print("Listening...")
    det_dict = {}

    output_path = "messages.jsonl"

    cnt = 0
    while True:
        records = consumer.poll(timeout_ms=1000)
        cnt += 1/25
        print(f"cnt = {cnt}")
        if cnt > 1:
            break
        for tp, msgs in records.items():
            print(f"Processing {len(msgs)} messages")
            for msg in msgs:
                cnt = 0 
                try:
                    data = msg.value
                    det = data.get('detections', [])
                    cam_id = data.get('cam_id', 'N/A')
                    frame_id = data.get('frame_id', 'N/A')
                    if len(det):
                        video_url = det[0].get('video_url', 'N/A').replace("file://","")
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
                            num_frames = get_total_frames(video_url)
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

                    # with open(output_path, "a") as f:
                    #     f.write(json.dumps(data) + "\n")
                    # exit()
                    
                except Exception as e:
                    print("Decode error:", e)
        time.sleep(1/25)

    #save det_dict
    for video_url, val in det_dict.items():
        output_json = video_url.replace(".mp4",f"_{project_name}.json")
        print(f"Saved {output_json}")

        with open(output_json, "w") as f:
            json.dump(val, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_name", default="detections", help="Kafka bootstrap server")
    args = parser.parse_args()
    main(args.project_name)