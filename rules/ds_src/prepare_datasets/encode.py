import os
import subprocess
from glob import glob
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from os import path as osp

# 📂 Thư mục chứa video gốc
input_folder = "/ssd1/thinhnv/LFVN/full_pipeline_test/viz_event"
# Có thể chỉnh pattern theo định dạng bạn dùng
video_extensions = ("*.avi", "*.mp4", "*.mkv", "*.mov")

def encode(input_path):
    # Giữ nguyên tên file, đổi đuôi thành .mp4
    # input_paths = glob(osp.join(input_path, "*"))
    if "_compressed.mp4" in input_path:
        return 0
    base = os.path.splitext(input_path)[0]
    output_path = f"{base}_compressed.mp4"

    print(f"🔄 Nén: {os.path.basename(input_path)} → {os.path.basename(output_path)}")

    # Lệnh FFmpeg nén H.264
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-vcodec", "libx265", "-crf", "28", "-preset", "fast",
        "-acodec", "aac",  # giữ âm thanh
        output_path
    ]

    # Chạy FFmpeg và đợi xong
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    # Kiểm tra thành công
    if result.returncode == 0 and os.path.exists(output_path):
        print(f"✅ Hoàn tất: {output_path}")
        os.remove(input_path)  # xóa file gốc
    else:
        print(f"❌ Lỗi khi nén: {input_path}")
        print(result.stderr.decode())
    return 0

# encode("/ssd1/thinhnv/DS_data_test/prepare_datasets/output_video.mp4")
input_folder = "/hdd1/thinhnv/DS_test_mAP"
videos_li = glob(os.path.join(input_folder, "*/*.mp4"))
with ProcessPoolExecutor(max_workers=10) as executor:
    futures = {executor.submit(encode, row): row for row in videos_li}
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


        
