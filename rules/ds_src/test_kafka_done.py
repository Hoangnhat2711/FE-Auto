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
    
def main(project_name):
    consumer = KafkaConsumer(
        "inference-output",
        bootstrap_servers="kafka:9092",
        auto_offset_reset="latest",
        enable_auto_commit=True,          
        group_id="group1_test12",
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
            # if cnt > 1:
            #     break
        for tp, msgs in records.items():
            print(f"Processing {len(msgs)} messages")
            for msg in msgs:
                cnt = 0 
                try:
                   logger.info(msg)
                    
                except Exception as e:
                    print("Decode error:", e)
        time.sleep(1/25)
main("thinh")