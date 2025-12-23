# Automation Test Tool

## 1. Giới thiệu

Automation Test Tool là công cụ dùng để **tự động kiểm thử end-to-end (full flow)** cho hệ thống AI/DeepStream trong môi trường EME. Tool hỗ trợ:

* Chạy batch test nhiều video CCTV
* Gửi/nhận dữ liệu qua Kafka
* Đánh giá rule (HM05, …)
* Sinh kết quả, log, map, và (tuỳ chọn) visualization

Tool được đóng gói và chạy trong **Docker container**, join vào network `eme` để giao tiếp với các service khác (Kafka, DeepStream, …).

---

## 2. Yêu cầu hệ thống

* Linux (khuyến nghị Ubuntu)
* Docker & Docker Compose
* Python >= 3.8
* Đã tồn tại Docker network: `ai_bridge_network`

Kiểm tra network:

```bash
docker network ls | grep ai_bridge_network
```


## 3. Cấu trúc thư mục (tham khảo)

```
Automation_test_tool_v1/
├── main.py
├── requirements.txt
├── rules/
│   ├── configs/
│   └── LFVN_Event_T10_Event_processed.xlsx
├── example_config.yaml
├── Dockerfile
└── README.md
```

---

## 4. File cấu hình (YAML)

Tool được chạy thông qua file config YAML.

### Ví dụ cấu hình

```yaml
# General
PROJECT_NAME: "Test_Fullflow_v2.5.3.0"
OUTPUT_DIR: ./experiments/
REPO_PATH: /ssd1/thinhnv/LFVN/git_repo/eme-ai
VIDEO_DIR: /hdd1/thinhnv/evidence_raw_video_cut_h265/
RULE_NAME: HM05  # all

# DeepStreams
RE_DETECT: True
KAFKA_TOPIC_NOTI: "inference-output"
KAFKA_TOPIC_DVR: "inference-input"
KAFKA_BROKER: "kafka:9092"

CAL_MAP: True
VIDEO_WITH_BBOX_LABEL: /hdd1/thinhnv/DS_test_mAP/

# Rules
RULES_CONFIG_DIR: /ssd1/thinhnv/Automation_test_tool_v1/rules/configs/configs_all
EVENT_LABEL_FILE: /ssd1/thinhnv/Automation_test_tool_v1/rules/LFVN_Event_T10_Event_processed.xlsx
MAX_WORKERS: 24
ENABLE_VISUALIZATION: False
CAMERA_CODE: linfox_DCBD-192_168_253_9
```

### Giải thích nhanh

| Key                  | Ý nghĩa                                    |
| -------------------- | ------------------------------------------ |
| PROJECT_NAME         | Tên version test                           |
| OUTPUT_DIR           | Thư mục lưu kết quả                        |
| VIDEO_DIR            | Thư mục video input                        |
| RULE_NAME            | Rule cần test (HM05 hoặc all)              |
| KAFKA_*              | Cấu hình Kafka (bắt buộc join network eme) |
| CAL_MAP              | Có tính mAP hay không                      |
| MAX_WORKERS          | Số worker xử lý song song                  |
| ENABLE_VISUALIZATION | Bật/tắt xuất video có bbox                 |

---

## 5. Install

pip install -r requirements.txt


## 7. Chạy Automation Test

Bên trong container:

```bash
python main.py --config /path/to/config.yaml
```

Ví dụ:

```bash
python main.py --config configs/example_config.yaml
```

---

## 8. Output

Sau khi chạy xong, kết quả sẽ được lưu tại:

```
OUTPUT_DIR/
└── Test_Fullflow_v2.5.3.0/
    ├── logs/
    ├── events/
    ├── metrics/
    ├── map_results/
    └── visualization/   # nếu ENABLE_VISUALIZATION=True
```

---

## 9. Troubleshooting

### Không connect được Kafka

* Kiểm tra container đã join `ai_bridge_network` network chưa
* Kiểm tra `KAFKA_BROKER=kafka:9092`
* Test:

```bash
ping kafka
```

### Chạy chậm / overload

* Giảm `MAX_WORKERS`
* Kiểm tra IO disk (video lớn)

---

## 10. Ghi chú

* Tool phù hợp cho **offline testing / regression test**
* Không tối ưu cho realtime
* Có thể tích hợp CI/CD để test theo version model

---

## 11. Contact

Maintainer: **Thinh Nguyen** **Huan Dinh**
AI Engineer – Computer Vision
