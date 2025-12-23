import cv2
import json
import os
from tqdm import tqdm 
from glob import glob
from os import path as osp
from concurrent.futures import ProcessPoolExecutor, as_completed

def visualize_bbox_from_json(json_path, output_path="/ssd1/thinhnv/LFVN/full_pipeline_test/viz_event"):

    rule_cam_event_code = "/".join(json_path.split("/")[-4:-1])
    new_out = osp.join(output_path, rule_cam_event_code)
    os.makedirs(new_out, exist_ok=True)

    # Đọc file JSON
    with open(json_path, "r") as f:
        data = json.load(f)

    if not data:
        print("❌ File JSON trống!")
        return

    # Lấy video path từ JSON (giả sử tất cả cùng một video)
    video_path = data[0]["video_url"]
    print(f"Processing {video_path}")
    if not os.path.exists(video_path):
        print(f"❌ Video không tồn tại: {video_path}")
        return

    # Mở video
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_output = osp.join(new_out, "viz_" + osp.basename(video_path))
    # Video writer
    out = cv2.VideoWriter(video_output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    # Gom bbox theo frame_id
    frame_dict = {}
    
    keep_frame = 12
    if "PL03" in json_path:
        keep_frame = 10000
    count_frame_bbox = 0

    for obj in data:
        fid = obj["frame_id"]
        if fid not in frame_dict:
            frame_dict[fid] = []
        frame_dict[fid].append(obj)

    last_bboxes = []  # lưu bbox của frame trước
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx in frame_dict:
            count_frame_bbox = 0
            last_bboxes = frame_dict[frame_idx]
        else:
            count_frame_bbox += 1
        
        if count_frame_bbox < keep_frame:
            for obj in last_bboxes:
                x1, y1, x2, y2 = obj["bbox"]
                class_name = obj["class_name"]
                track_id = obj["track_id"]
                conf = obj["confidence"]

                # Vẽ bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame, f"{class_name} {conf:.2f} ID:{track_id}",
                            (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Ghi frame
            out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    # print(f"✅ Đã lưu video kết quả tại: {output_path}")
    return 0 

video_event = "/ssd1/thinhnv/LFVN/full_pipeline_test/ouptut_full_pipeline/"
json_li = glob(video_event + "*/*/*/*_event.json")
# for json_p in tqdm(json_li):
#     visualize_bbox_from_json(json_p)

with ProcessPoolExecutor(max_workers=64) as executor:
    futures = {executor.submit(visualize_bbox_from_json, json_p): json_p for json_p in json_li}
    for future in tqdm(as_completed(futures), total=len(futures)):
        res = future.result()
        if res:
            results.append(res)
        try:
            res = future.result()
            if res:
                results.append(res)
        except Exception as e:
            # pass
            # row = futures[future]
            logger.error(f"Error: {e}")