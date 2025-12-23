import os
import json
from glob import glob
from tqdm import tqdm 

# Thư mục chứa nhiều file json của bạn
json_folder = "/ssd1/thinhnv/LFVN/auto_test_dev/experiments/MHE01_config_layout_min_2_cam_80_iou_1/MHE01/False_Negative/linfox_DCBD-192_168_253_80/"

json_files = glob(json_folder + "*/*.json")

target_class = [
    "forklift",
    "hand_pallet_jack",
    "electric_pallet_jack",
    "reach_truck"
]

# Đếm số lần mỗi class xuất hiện
class_counter = {cls: 0 for cls in target_class}

# Đếm số file có/không có target class
file_with_target = 0
file_without_target = 0

for filename in tqdm(json_files):
    if not filename.endswith(".json"):
        continue

    file_path = os.path.join(json_folder, filename)

    try:
        with open(file_path, "r") as f:
            data = json.load(f)

        detections = data.get("detections", [])

        found_target = False  # flag để kiểm tra file này có target class không

        for det in detections:
            cls_name = det.get("class_name")
            if cls_name in class_counter:
                class_counter[cls_name] += 1
                found_target = True

        if found_target:
            file_with_target += 1
        else:
            file_without_target += 1

    except Exception as e:
        print(f"Error reading {file_path}: {e}")

print("===== SUMMARY =====")
for cls, count in class_counter.items():
    print(f"{cls}: {count}")

print("\n===== FILE COUNT =====")
print(f"Files WITH target class : {file_with_target}")
print(f"Files WITHOUT target class: {file_without_target}")
