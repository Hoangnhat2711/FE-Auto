import subprocess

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


frames = get_total_frames_estimate("/hdd1/thinhnv/evidence_raw_video_cut_h265/HM05/linfox_DCBD-192_168_253_9/0ad8ef28-3af3-4256-9527-d0822d909eae_llava_True/1760330348.mp4")
print(frames)