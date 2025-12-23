import cv2
import os
import random
from pathlib import Path
from parse_cvat_xml import parse_cvat_xml
from glob import glob
import time
from tqdm import tqdm


IMAGE_DIR_FULL = "/hdd1/thinhnv/LFVN_T11_Test_Labled/DCBN_1k/"
CVAT_XML = "/hdd1/thinhnv/LFVN_T11_Test_Labled/DCBN_1k_labels_Cvat/annotations.xml"
TXT_LABELS = "/hdd1/thinhnv/LFVN_T11_Test_Labled/DCBN_1k_labels"
OUT_FOLDER = "/hdd1/thinhnv/DS_test_mAP"
OUT_VIDEO = "output_video.mp4"
OUT_LABEL_DIR = "yolo_video_labels"

FPS = 25
DURATION = 180
TOTAL_FRAMES = FPS * DURATION

os.makedirs(OUT_LABEL_DIR, exist_ok=True)

# Mapping label sang YOLO ID
LABEL_MAP = {
    "product_package": 0,
    "pallet": 1,
    "person": 2
}

def convert_to_yolo(box):
    w = box["width"]
    h = box["height"]
    x_center = (box["xtl"] + box["xbr"]) / 2 / w
    y_center = (box["ytl"] + box["ybr"]) / 2 / h
    bw = (box["xbr"] - box["xtl"]) / w
    bh = (box["ybr"] - box["ytl"]) / h

    cls = LABEL_MAP.get(box["label"], -1)
    return cls, x_center, y_center, bw, bh


def pick_random_no_adjacent(images, n_frames):
    result = []
    last = None
    for _ in range(n_frames):
        img = random.choice(images)
        while img == last:
            img = random.choice(images)
        last = img
        result.append(img)
    return result


def build():
    print("Đọc toàn bộ label từ CVAT XML...")
    # label_data = parse_cvat_xml(CVAT_XML)

    label_data = glob(os.path.join(TXT_LABELS, "*/obj_train_data/*.txt"))
    label_data_dict = {}
    for label_file in label_data:
        label_data_dict[os.path.basename(label_file)] = label_file

    images_fol = glob(os.path.join(IMAGE_DIR_FULL, "*"))

    for IMAGE_DIR in images_fol:
        print(f"Tạo video từ thư mục: {IMAGE_DIR}")
        save_fol = os.path.join(OUT_FOLDER, os.path.basename(IMAGE_DIR))
        os.makedirs(save_fol, exist_ok=True)
        timestamp_save = int(time.time())
        OUT_VIDEO = os.path.join(save_fol, f"{timestamp_save}.mp4")

        images = sorted(os.listdir(IMAGE_DIR))
        seq = pick_random_no_adjacent(images, TOTAL_FRAMES)

        sample = cv2.imread(os.path.join(IMAGE_DIR, images[0]))
        H, W = sample.shape[:2]

        writer = cv2.VideoWriter(
            OUT_VIDEO,
            cv2.VideoWriter_fourcc(*"mp4v"),
            FPS,
            (W, H)
        )

        for idx, img_name in tqdm(enumerate(seq)):
            # print(f"Xử lý frame {idx+1}/{TOTAL_FRAMES}: {img_name}")
            img_path = os.path.join(IMAGE_DIR, img_name)
            frame = cv2.imread(img_path)
            writer.write(frame)

            # ---- Generate YOLO TXT ----
            save_fol_txt = os.path.join(save_fol, "labels")
            os.makedirs(save_fol_txt, exist_ok=True)

            name_get_txt = img_name.replace("jpg","txt")
            old_txt = label_data_dict.get(name_get_txt, [])
            new_name_txt = os.path.join(save_fol_txt, f"{idx:06d}.txt")
            os.system(f"cp {old_txt} {new_name_txt}")
            # with open(label_txt, "w") as f:
            #     for b in boxes:
            #         cls, xc, yc, bw, bh = convert_to_yolo(b)
            #         if cls >= 0:
            #             f.write(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

            # if idx % 500 == 0:
            #     print(f"Đã tạo {idx}/{TOTAL_FRAMES} frames")

        writer.release()
        print("🎉 Xong! Video + YOLO labels đã hoàn tất.")


if __name__ == "__main__":
    build()

