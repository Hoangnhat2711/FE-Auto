import json

# --- Đọc JSON từ file ---
with open("/ssd1/thinhnv/LFVN/auto_test_dev/configs/configs_all/MHE01.json", "r") as f1:
    data1 = json.load(f1)

with open("/ssd1/thinhnv/LFVN/auto_test_dev/configs/MHE01_config_v2_camzone.json", "r") as f2:
    data2 = json.load(f2)

# --- Cập nhật cam_zones từ json2 sang json1 ---
for cam_id, cam_info in data1.items():
    if cam_id in data2 and "cam_zones" in data2[cam_id]:
        cam_info["cam_zones"] = data2[cam_id]["cam_zones"]

# --- Lưu kết quả nếu muốn ---
with open("json_merged.json", "w") as f_out:
    json.dump(data1, f_out, indent=2)

print("Đã cập nhật cam_zones từ JSON2 vào JSON1 thành công!")
