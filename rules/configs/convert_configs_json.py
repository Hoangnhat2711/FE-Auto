import csv
import json
import ast
from collections import defaultdict
from pathlib import Path

# === Cấu hình đường dẫn ===
csv_path = "[EME] LFVN Camera Rule Config AI V2 - 11 Aug 2025 - Current AI V2 Config.csv"             # <-- thay bằng đường dẫn file CSV của bạn
output_dir = Path("rules_json")      # thư mục xuất JSON
output_dir.mkdir(exist_ok=True)

# === Đọc CSV ===
rules = defaultdict(dict)
with open(csv_path, "r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    current_camera = None

    for row in reader:
        # Xác định camera_code
        if row["camera_code"].strip():
            current_camera = row["camera_code"].strip()

        if not current_camera:
            continue  # bỏ qua nếu chưa có camera

        # Bỏ qua dòng không có JSON
        json_str = row["Json"].strip()
        if not json_str:
            continue

        # Parse JSON string
        try:
            parsed_json = ast.literal_eval(json_str)
        except Exception as e:
            print(f"⚠️ Lỗi parse JSON tại camera {current_camera}: {e}")
            continue

        rule_code = row["rule_code"].strip()
        if not rule_code:
            continue

        # Gộp vào rule tương ứng
        rules[rule_code][current_camera] = parsed_json

# === Ghi từng rule_code thành 1 file JSON ===
for rule_code, cams in rules.items():
    out_path = output_dir / f"{rule_code}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cams, f, ensure_ascii=False, indent=2)
    print(f"✅ Đã lưu: {out_path}")
