import json
import os
from tqdm import tqdm
from glob import glob
from datetime import datetime
import pandas as pd


name_class = {
    0: "container",
    1: "forklift",
    2: "hand_pallet_jack",
    3: "electric_pallet_jack",
    4: "reach_truck",
    5: "product_package",
    6: "pallet",
    7: "Head",
    8: "Body",
    9: "Legs",
    10: "MHE_Lifter",
    11: "MHE_Body",
    12: "Alcohol_testing_tool",
    13: "truck",
    14: "person",
    15: "Beacon_light"
}


def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    return inter / (areaA + areaB - inter + 1e-6)


def yolo_to_xyxy(cls, xc, yc, w, h, img_w, img_h):
    xc *= img_w
    yc *= img_h
    w *= img_w
    h *= img_h
    x1 = xc - w / 2
    y1 = yc - h / 2
    x2 = xc + w / 2
    y2 = yc + h / 2
    return [x1, y1, x2, y2]


def compute_ap(preds_all, gts_all, iou_th=0.5):
    preds_all = sorted(preds_all, key=lambda x: -x["confidence"])

    tp, fp = [], []
    matched = set()

    for p in preds_all:
        frame_id = p["frame_id"]
        cid = p["class_id"]
        pred_box = p["bbox"]

        gts = gts_all.get(frame_id, [])
        best_iou = 0
        best_idx = -1

        for i, g in enumerate(gts):
            if g["class_id"] != cid:
                continue

            key = (frame_id, i)
            if key in matched:
                continue

            iou_val = iou(pred_box, g["bbox"])
            if iou_val > best_iou:
                best_iou = iou_val
                best_idx = i

        if best_iou >= iou_th and best_idx >= 0:
            tp.append(1)
            fp.append(0)
            matched.add((frame_id, best_idx))
        else:
            fp.append(1)
            tp.append(0)

    total_gt = sum(len(v) for v in gts_all.values())
    tp_cum = fp_cum = 0
    recalls = []
    precisions = []

    for t, f in zip(tp, fp):
        tp_cum += t
        fp_cum += f
        precisions.append(tp_cum / (tp_cum + fp_cum + 1e-6))
        recalls.append(tp_cum / (total_gt + 1e-6))

    ap = 0
    for i in range(1, len(recalls)):
        ap += (recalls[i] - recalls[i - 1]) * precisions[i]

    return ap, total_gt, len(preds_all)


def compute_map_video(json_file, label_folder, img_w=1920, img_h=1080, verbose=True):
    """
    Tính mAP cho 1 video
    Returns: dict chứa thông tin chi tiết
    """
    # Load prediction JSON
    with open(json_file, "r") as f:
        preds_json = json.load(f)

    preds_by_class = {}
    gts_by_class = {}

    # =======================
    # LOAD PREDICTIONS
    # =======================
    li_frame_id = preds_json["li_frame_id"]
    li_frame_id = [int(v) for v in li_frame_id]
    
    for p in preds_json["detections"]:
        cid = p["class_id"]
        preds_by_class.setdefault(cid, [])
        preds_by_class[cid].append({
            "frame_id": p["frame_id"],
            "bbox": p["bbox"],
            "confidence": p["confidence"],
            "class_id": cid,
            "class_name": p["class_name"]
        })

    # =======================
    # LOAD GT LABELS
    # =======================
    for file in os.listdir(label_folder):
        if not file.endswith(".txt"):
            continue
        frame_id = int(os.path.splitext(file)[0])
        if frame_id not in li_frame_id:
            continue
        with open(os.path.join(label_folder, file), "r") as f:
            for line in f:
                cls, xc, yc, w, h = map(float, line.split())
                cls = int(cls)
                bbox = yolo_to_xyxy(cls, xc, yc, w, h, img_w, img_h)

                gts_by_class.setdefault(cls, {})
                gts_by_class[cls].setdefault(frame_id, [])
                gts_by_class[cls][frame_id].append({
                    "bbox": bbox,
                    "class_id": cls
                })

    # =======================
    # TÍNH AP TỪNG CLASS
    # =======================
    class_results = []
    aps = []
    
    for cid in sorted(set(list(preds_by_class.keys()) + list(gts_by_class.keys()))):
        preds = preds_by_class.get(cid, [])
        gts = gts_by_class.get(cid, {})

        ap, num_gt, num_pred = compute_ap(preds, gts)
        aps.append(ap)
        
        class_info = {
            "class_id": cid,
            "class_name": name_class.get(cid, f"class_{cid}"),
            "ap": ap,
            "num_gt": num_gt,
            "num_pred": num_pred
        }
        class_results.append(class_info)
        
        if verbose:
            print(f"  AP class_name={class_info['class_name']:20s} class_id={cid:2d}: {ap:.4f} (GT:{num_gt:4d}, Pred:{num_pred:4d})")

    map50 = sum(aps) / len(aps) if len(aps) > 0 else 0
    
    return {
        "map50": map50,
        "class_results": class_results,
        "num_classes": len(aps),
        "total_gt": sum([cr["num_gt"] for cr in class_results]),
        "total_pred": sum([cr["num_pred"] for cr in class_results])
    }

def save_class_average_to_txt_table(class_df, output_dir, timestamp):
    """
    Lưu bảng class average ra file txt với format bảng đẹp
    
    Args:
        class_df: DataFrame chứa class average results
        output_dir: Thư mục output
        timestamp: Timestamp string
    """
    txt_file = os.path.join(output_dir, f"classes_average_{timestamp}.txt")
    
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write("="*120 + "\n")
        f.write(f"{'PER-CLASS AVERAGE RESULTS':^120}\n")
        f.write("="*120 + "\n\n")
        
        # Header với căn chỉnh
        header = (
            f"{'ID':<5} | "
            f"{'Class Name':<30} | "
            f"{'Avg AP':>12} | "
            f"{'Total GT':>12} | "
            f"{'Total Pred':>12} | "
            f"{'Videos':>8}"
        )
        f.write(header + "\n")
        f.write("-"*120 + "\n")
        
        # Data rows với căn chỉnh
        for idx, row in class_df.iterrows():
            line = (
                f"{row['class_id']:<5} | "
                f"{row['class_name']:<30} | "
                f"{row['avg_ap']:>12.6f} | "
                f"{row['total_gt']:>12,} | "
                f"{row['total_pred']:>12,} | "
                f"{row['num_videos']:>8}"
            )
            f.write(line + "\n")
        
        f.write("="*120 + "\n\n")
        
        # Summary
        f.write("SUMMARY:\n")
        f.write("-"*120 + "\n")
        f.write(f"Total classes: {len(class_df)}\n")
        f.write(f"Mean AP      : {class_df['avg_ap'].mean():.6f}\n")
        f.write(f"Median AP    : {class_df['avg_ap'].median():.6f}\n")
        f.write(f"Min AP       : {class_df['avg_ap'].min():.6f} ({class_df.loc[class_df['avg_ap'].idxmin(), 'class_name']})\n")
        f.write(f"Max AP       : {class_df['avg_ap'].max():.6f} ({class_df.loc[class_df['avg_ap'].idxmax(), 'class_name']})\n")
        f.write(f"\nTotal GT     : {class_df['total_gt'].sum():,}\n")
        f.write(f"Total Pred   : {class_df['total_pred'].sum():,}\n")
        f.write(f"Total Videos : {class_df['num_videos'].max()}\n")
    
    print(f"✓ Class average text report saved to: {txt_file}")

def compute_map_multiple_videos(video_configs, output_dir="./map_results", img_w=1920, img_h=1080):
    """
    Tính mAP cho nhiều video
    
    Args:
        video_configs: List of dict, mỗi dict có format:
            {
                "name": "video_name",
                "json_file": "path/to/prediction.json",
                "label_folder": "path/to/labels/"
            }
        output_dir: Thư mục lưu kết quả
        img_w, img_h: Kích thước ảnh
    
    Returns:
        dict chứa kết quả tổng hợp
    """
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("="*80)
    print("COMPUTING mAP FOR MULTIPLE VIDEOS")
    print("="*80)
    
    # Tính mAP cho từng video
    for idx, config in enumerate(tqdm(video_configs, desc="Processing videos")):
        video_name = config["name"]
        json_file = config["json_file"]
        label_folder = config["label_folder"]
        
        print(f"\n[{idx+1}/{len(video_configs)}] Video: {video_name}")
        print("-" * 80)
        
        try:
            result = compute_map_video(json_file, label_folder, img_w, img_h, verbose=True)
            result["video_name"] = video_name
            result["json_file"] = json_file
            result["label_folder"] = label_folder
            result["status"] = "success"
            
            print(f"\n  => mAP@0.5 = {result['map50']:.4f}")
            
        except Exception as e:
            print(f"  ERROR: {str(e)}")
            result = {
                "video_name": video_name,
                "json_file": json_file,
                "label_folder": label_folder,
                "status": "failed",
                "error": str(e),
                "map50": 0,
                "class_results": [],
                "num_classes": 0,
                "total_gt": 0,
                "total_pred": 0
            }
        
        all_results.append(result)
    
    # =======================
    # TÍNH TRUNG BÌNH CHO TẤT CẢ VIDEO
    # =======================
    print("\n" + "="*80)
    print("COMPUTING AVERAGE ACROSS ALL VIDEOS")
    print("="*80)
    
    successful_results = [r for r in all_results if r["status"] == "success"]
    
    if len(successful_results) == 0:
        print("No successful video results!")
        return None
    
    # Tính mAP trung bình cho từng class
    class_ap_dict = {}
    for result in successful_results:
        for class_res in result["class_results"]:
            cid = class_res["class_id"]
            if cid not in class_ap_dict:
                class_ap_dict[cid] = {
                    "class_name": class_res["class_name"],
                    "aps": [],
                    "total_gt": 0,
                    "total_pred": 0
                }
            class_ap_dict[cid]["aps"].append(class_res["ap"])
            class_ap_dict[cid]["total_gt"] += class_res["num_gt"]
            class_ap_dict[cid]["total_pred"] += class_res["num_pred"]
    
    # Tổng hợp kết quả trung bình
    avg_class_results = []
    for cid in sorted(class_ap_dict.keys()):
        info = class_ap_dict[cid]
        avg_ap = sum(info["aps"]) / len(info["aps"])
        avg_class_results.append({
            "class_id": cid,
            "class_name": info["class_name"],
            "avg_ap": avg_ap,
            "total_gt": info["total_gt"],
            "total_pred": info["total_pred"],
            "num_videos": len(info["aps"])
        })
        print(f"Class {info['class_name']:20s} (id={cid:2d}): avg_AP={avg_ap:.4f} (GT:{info['total_gt']:5d}, Pred:{info['total_pred']:5d}, Videos:{len(info['aps'])})")
    
    overall_map = sum([r["map50"] for r in successful_results]) / len(successful_results)
    
    summary = {
        "timestamp": timestamp,
        "num_videos": len(video_configs),
        "num_successful": len(successful_results),
        "num_failed": len(video_configs) - len(successful_results),
        "overall_map50": overall_map,
        "avg_class_results": avg_class_results,
        "video_results": all_results
    }
    
    print("\n" + "="*80)
    print(f"OVERALL mAP@0.5 = {overall_map:.4f} ({len(successful_results)}/{len(video_configs)} videos)")
    print("="*80)
    
    # =======================
    # LƯU KẾT QUẢ
    # =======================
    # 1. Lưu summary JSON
    summary_file = os.path.join(output_dir, f"map_summary_{timestamp}.json")
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to: {summary_file}")
    
    # 2. Lưu bảng tổng hợp video
    video_df = pd.DataFrame([{
        "video_name": r["video_name"],
        "map50": r["map50"],
        "num_classes": r["num_classes"],
        "total_gt": r["total_gt"],
        "total_pred": r["total_pred"],
        "status": r["status"]
    } for r in all_results])
    
    # video_csv = os.path.join(output_dir, f"videos_summary_{timestamp}.csv")
    # video_df.to_csv(video_csv, index=False)
    # print(f"Saved video summary to: {video_csv}")
    
    # 3. Lưu bảng chi tiết per-class average
    class_df = pd.DataFrame(avg_class_results)
    # class_csv = os.path.join(output_dir, f"classes_average_{timestamp}.csv")
    # class_df.to_csv(class_csv, index=False)
    save_class_average_to_txt_table(class_df, output_dir, timestamp)
    # print(f"Saved class average to: {class_csv}")
    
    # 4. Lưu bảng chi tiết từng video, từng class
    detailed_rows = []
    for result in successful_results:
        for class_res in result["class_results"]:
            detailed_rows.append({
                "video_name": result["video_name"],
                "class_id": class_res["class_id"],
                "class_name": class_res["class_name"],
                "ap": class_res["ap"],
                "num_gt": class_res["num_gt"],
                "num_pred": class_res["num_pred"]
            })
    
    if len(detailed_rows) > 0:
        detailed_df = pd.DataFrame(detailed_rows)
        detailed_csv = os.path.join(output_dir, f"detailed_results_{timestamp}.csv")
        detailed_df.to_csv(detailed_csv, index=False)
        print(f"Saved detailed results to: {detailed_csv}")
    
    return summary


# ============================
# EXAMPLE USAGE
# ============================

if __name__ == "__main__":
    
    # Cách 1: Định nghĩa thủ công
    # video_configs = [
    #     {
    #         "name": "linfox_DCBD-192_168_253_2",
    #         "json_file": "/hdd1/thinhnv/DS_test_mAP/linfox_DCBD-192_168_253_2/1765171646_compressed.json",
    #         "label_folder": "/hdd1/thinhnv/DS_test_mAP/linfox_DCBD-192_168_253_2/labels/"
    #     },
    #     # Thêm các video khác ở đây
    #     # {
    #     #     "name": "video_2",
    #     #     "json_file": "/path/to/video2.json",
    #     #     "label_folder": "/path/to/video2/labels/"
    #     # },
    # ]
    
    # Cách 2: Tự động tìm tất cả video trong 1 thư mục
    base_dir = "/hdd1/thinhnv/DS_test_mAP/"
    video_configs = []
    for video_folder in glob(os.path.join(base_dir, "*/"))[:5]:
        video_name = os.path.basename(video_folder.rstrip("/"))
        json_files = glob(os.path.join(video_folder, "*.json"))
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