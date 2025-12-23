import json
import os
import glob
from collections import defaultdict

INTERVAL = 6

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from datetime import datetime

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from datetime import datetime

def create_dashboard(reports, summary, output_path="frame_analysis_dashboard.png"):
    """
    Tạo dashboard tổng hợp với các biểu đồ phân tích frame
    Tối ưu cho trường hợp có nhiều videos và ít/không missing frames
    
    Args:
        reports: List of per-video reports
        summary: Global summary dictionary
        output_path: Path to save dashboard image
    """
    # Chuẩn bị dữ liệu
    num_frames = [r['num_frames'] for r in reports]
    expected_frames = [r['expected_count'] for r in reports]
    actual_frames = [r['actual_count'] for r in reports]
    missing_frames = [r['missing_count'] for r in reports]
    
    # Tính missing ratio cho từng video
    missing_ratios = []
    for r in reports:
        if r['expected_count'] > 0:
            ratio = (r['missing_count'] / r['expected_count']) * 100
            missing_ratios.append(ratio)
        else:
            missing_ratios.append(0)
    
    # Tìm videos có missing frames (nếu có)
    videos_with_missing = [(i, r) for i, r in enumerate(reports) if r['missing_count'] > 0]
    
    # Tạo figure với GridSpec
    fig = plt.figure(figsize=(20, 12))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)
    
    # Màu sắc
    color_primary = '#3498db'
    color_success = '#2ecc71'
    color_warning = '#f39c12'
    color_danger = '#e74c3c'
    
    # === 1. Title và Summary Statistics ===
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis('off')
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    global_missing_ratio = 0
    if summary['total_expected'] > 0:
        global_missing_ratio = (summary['total_missing'] / summary['total_expected']) * 100
    
    # Status indicator
    status_emoji = "✅" if global_missing_ratio == 0 else "⚠️" if global_missing_ratio < 5 else "❌"
    status_text = "PERFECT" if global_missing_ratio == 0 else "GOOD" if global_missing_ratio < 5 else "NEEDS ATTENTION"
    status_color = '#2ecc71' if global_missing_ratio == 0 else '#f39c12' if global_missing_ratio < 5 else '#e74c3c'
    
    title_text = f"FRAME ANALYSIS DASHBOARD - {status_emoji} {status_text}\n"
    
    summary_text = (
        f"Generated: {timestamp}\n\n"
        f"GLOBAL SUMMARY\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"Total Videos: {summary['videos']}  |  "
        f"Total Frames: {summary['total_num_frames']:,}  |  "
        f"Expected: {summary['total_expected']:,}  |  "
        f"Actual: {summary['total_actual']:,}  |  "
        f"Missing: {summary['total_missing']:,}  |  "
        f"Missing Ratio: {global_missing_ratio:.2f}%"
    )
    
    ax_title.text(0.5, 0.5, title_text + summary_text, 
                  ha='center', va='center', fontsize=14, 
                  family='monospace', weight='bold',
                  bbox=dict(boxstyle='round', facecolor=status_color, alpha=0.2))
    
    # === 2. Pie Chart: Global Distribution ===
    ax1 = fig.add_subplot(gs[1, 0])
    
    if summary['total_missing'] > 0:
        pie_data = [summary['total_actual'], summary['total_missing']]
        pie_labels = ['Actual Frames', 'Missing Frames']
        pie_colors = [color_success, color_danger]
        explode = (0, 0.1)
    else:
        pie_data = [summary['total_actual']]
        pie_labels = ['All Frames Present']
        pie_colors = [color_success]
        explode = None
    
    wedges, texts, autotexts = ax1.pie(pie_data, labels=pie_labels, autopct='%1.1f%%',
                                        colors=pie_colors, startangle=90, explode=explode,
                                        textprops={'fontsize': 11, 'weight': 'bold'})
    ax1.set_title('Global Frame Distribution', fontsize=14, weight='bold', pad=15)
    
    # === 3. Histogram: Frame Distribution ===
    ax2 = fig.add_subplot(gs[1, 1])
    
    ax2.hist(num_frames, bins=30, color=color_primary, alpha=0.7, edgecolor='black')
    ax2.axvline(np.mean(num_frames), color=color_danger, linestyle='--', 
                linewidth=2, label=f'Mean: {np.mean(num_frames):.0f}')
    ax2.axvline(np.median(num_frames), color=color_warning, linestyle='--', 
                linewidth=2, label=f'Median: {np.median(num_frames):.0f}')
    
    ax2.set_xlabel('Number of Frames per Video', fontsize=11, weight='bold')
    ax2.set_ylabel('Frequency', fontsize=11, weight='bold')
    ax2.set_title('Frame Count Distribution', fontsize=14, weight='bold', pad=15)
    ax2.legend(loc='upper right', framealpha=0.9)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    # === 4. Statistics Box ===
    ax3 = fig.add_subplot(gs[1, 2])
    ax3.axis('off')
    
    stats_text = (
        f"FRAME STATISTICS\n"
        f"{'='*35}\n\n"
        f"Mean frames/video   : {np.mean(num_frames):.1f}\n"
        f"Median frames/video : {np.median(num_frames):.1f}\n"
        f"Min frames          : {np.min(num_frames)}\n"
        f"Max frames          : {np.max(num_frames)}\n"
        f"Std deviation       : {np.std(num_frames):.1f}\n\n"
        f"Mean expected/video : {np.mean(expected_frames):.1f}\n"
        f"Mean actual/video   : {np.mean(actual_frames):.1f}\n\n"
        f"Videos with missing : {len(videos_with_missing)}/{summary['videos']}\n"
        f"Perfect videos      : {summary['videos'] - len(videos_with_missing)}/{summary['videos']}"
    )
    
    ax3.text(0.5, 0.5, stats_text, 
             ha='center', va='center', fontsize=11, 
             family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
    
    # === 5. Videos with Missing Frames (if any) ===
    if videos_with_missing:
        ax4 = fig.add_subplot(gs[2, :2])
        
        indices = [x[0] for x in videos_with_missing]
        missing_counts = [x[1]['missing_count'] for x in videos_with_missing]
        cam_ids = [x[1]['cam_id'][:20] + '...' if len(x[1]['cam_id']) > 20 else x[1]['cam_id'] 
                   for x in videos_with_missing]
        
        bars = ax4.barh(range(len(videos_with_missing)), missing_counts, 
                        color=color_danger, alpha=0.8, edgecolor='black')
        
        ax4.set_yticks(range(len(videos_with_missing)))
        ax4.set_yticklabels([f"#{idx}: {cid}" for idx, cid in zip(indices, cam_ids)], 
                            fontsize=9)
        ax4.set_xlabel('Missing Frames', fontsize=11, weight='bold')
        ax4.set_title(f'Videos with Missing Frames ({len(videos_with_missing)} videos)', 
                     fontsize=14, weight='bold', pad=15)
        ax4.grid(axis='x', alpha=0.3, linestyle='--')
        
        # Add value labels
        for i, (bar, count) in enumerate(zip(bars, missing_counts)):
            width = bar.get_width()
            ax4.text(width, bar.get_y() + bar.get_height()/2.,
                    f' {count}',
                    ha='left', va='center', fontsize=9, weight='bold')
    else:
        ax4 = fig.add_subplot(gs[2, :2])
        ax4.axis('off')
        success_text = (
            "🎉 EXCELLENT! 🎉\n\n"
            "NO MISSING FRAMES DETECTED\n"
            f"All {summary['videos']} videos are complete\n"
            f"Total {summary['total_actual']:,} frames processed successfully"
        )
        ax4.text(0.5, 0.5, success_text, 
                ha='center', va='center', fontsize=16, 
                weight='bold', color=color_success,
                bbox=dict(boxstyle='round', facecolor=color_success, alpha=0.2))
    
    # === 6. Top/Bottom 5 Videos by Frame Count ===
    ax5 = fig.add_subplot(gs[2, 2])
    ax5.axis('off')
    
    # Sort by num_frames
    sorted_by_frames = sorted(enumerate(reports), key=lambda x: x[1]['num_frames'], reverse=True)
    top_5 = sorted_by_frames[:5]
    bottom_5 = sorted_by_frames[-5:] if len(sorted_by_frames) > 5 else []
    
    table_data = []
    
    # Top 5
    for i, (idx, r) in enumerate(top_5, 1):
        cam_id = r['cam_id'][:12] + '...' if len(r['cam_id']) > 12 else r['cam_id']
        table_data.append([
            f"🔝{i}",
            cam_id,
            f"{r['num_frames']}",
            "✅" if r['missing_count'] == 0 else f"❌{r['missing_count']}"
        ])
    
    # Separator
    if bottom_5:
        table_data.append(['─'*4, '─'*15, '─'*6, '─'*6])
        
        # Bottom 5
        for i, (idx, r) in enumerate(reversed(bottom_5), 1):
            cam_id = r['cam_id'][:12] + '...' if len(r['cam_id']) > 12 else r['cam_id']
            table_data.append([
                f"🔻{i}",
                cam_id,
                f"{r['num_frames']}",
                "✅" if r['missing_count'] == 0 else f"❌{r['missing_count']}"
            ])
    
    table = ax5.table(cellText=table_data,
                     colLabels=['', 'Camera ID', 'Frames', 'Status'],
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.15, 0.45, 0.2, 0.2])
    
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.8)
    
    # Style header
    for i in range(4):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style rows
    for i in range(1, len(table_data) + 1):
        for j in range(4):
            if '─' in str(table_data[i-1][0]):
                table[(i, j)].set_facecolor('#95a5a6')
            elif i % 2 == 0:
                table[(i, j)].set_facecolor('#ecf0f1')
            else:
                table[(i, j)].set_facecolor('white')
    
    ax5.set_title('Top 5 Highest & Bottom 5 Lowest Frame Counts', 
                  fontsize=13, weight='bold', pad=15)
    
    # Save dashboard
    plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print(f"\n✓ Dashboard saved to: {output_path}")
    
    plt.close()


def expected_frames(num_frames: int, interval: int):
    """
    Sinh danh sách frame ID đúng theo interval
    """
    return list(range(0, num_frames, interval))


def analyze_json(json_path: str):
    with open(json_path, "r") as f:
        data = json.load(f)

    li_frame_id = data.get("li_frame_id", [])
    num_frames = data.get("num_frames", 0)
    cam_id = data.get("cam_id", os.path.basename(json_path))

    expected = expected_frames(num_frames, INTERVAL)

    set_expected = set(expected)
    set_actual = set(li_frame_id)

    missing = sorted(set_expected - set_actual)
    extra = sorted(set_actual - set_expected)

    return {
        "cam_id": cam_id,
        "num_frames": num_frames,
        "expected_count": len(expected),
        "actual_count": len(li_frame_id),
        "missing_count": len(missing),
        "extra_count": len(extra),
        "missing_samples": missing[:],  # lấy vài frame thiếu để debug
    }


def analyze_folder(json_dir: str, project_name: str):
    # json_files = glob.glob(os.path.join(json_dir, f"*/*_{project_name}.json"))

    json_files = glob.glob(
        os.path.join(json_dir, f"**/*_{project_name}.json"),
        recursive=True
    )

    reports = []
    summary = defaultdict(int)

    for jf in json_files:
        r = analyze_json(jf)
        reports.append(r)

        summary["videos"] += 1
        summary["total_num_frames"] += r["num_frames"]
        summary["total_expected"] += r["expected_count"]
        summary["total_actual"] += r["actual_count"]
        summary["total_missing"] += r["missing_count"]

    return reports, summary

def save_report_to_file(reports, summary, output_txt="frame_analysis_report.txt"):
    """
    Save report to text file with exact format
    
    Args:
        reports: List of per-video reports
        summary: Global summary dictionary
        output_txt: Path to save text report
    """

    with open(output_txt, 'w', encoding='utf-8') as f:
        f.write("===== PER VIDEO REPORT MISSING =====\n")
        for r in reports:
            if r['expected_count'] != r['actual_count']:
                f.write(
                    f"- {r['cam_id']}\n"
                    f"  num_frames     : {r['num_frames']}\n"
                    f"  expected_frames: {r['expected_count']}\n"
                    f"  actual_frames  : {r['actual_count']}\n"
                    f"  missing_frames : {r['missing_count']}\n"
                    f"  missing_sample : {r['missing_samples']}\n\n"
                )

        f.write("\n===== GLOBAL SUMMARY =====\n")
        f.write(f"Total videos        : {summary['videos']}\n")
        f.write(f"Total num_frames    : {summary['total_num_frames']}\n")
        f.write(f"Total expected      : {summary['total_expected']}\n")
        f.write(f"Total actual        : {summary['total_actual']}\n")
        f.write(f"Total missing       : {summary['total_missing']}\n")

        if summary["total_expected"] > 0:
            miss_ratio = summary["total_missing"] / summary["total_expected"] * 100
            f.write(f"Missing ratio (%)   : {miss_ratio:.2f}%\n")
    
    print(f"✓ Text report saved to: {output_txt}")

def print_report(reports, summary, output_dir):
    print("===== PER VIDEO REPORT =====")
    for r in reports:
        print(
            f"- {r['cam_id']}\n"
            f"  num_frames     : {r['num_frames']}\n"
            f"  expected_frames: {r['expected_count']}\n"
            f"  actual_frames  : {r['actual_count']}\n"
            f"  missing_frames : {r['missing_count']}\n"
            f"  missing_sample : {r['missing_samples']}\n"
        )

    print("\n===== GLOBAL SUMMARY =====")
    print(f"Total videos        : {summary['videos']}")
    print(f"Total num_frames    : {summary['total_num_frames']}")
    print(f"Total expected      : {summary['total_expected']}")
    print(f"Total actual        : {summary['total_actual']}")
    print(f"Total missing       : {summary['total_missing']}")

    if summary["total_expected"] > 0:
        miss_ratio = summary["total_missing"] / summary["total_expected"] * 100
        print(f"Missing ratio (%)   : {miss_ratio:.2f}%")

    # create_dashboard(reports, summary, output_path="frame_analysis_dashboard.png")
    output_txt = os.path.join(output_dir, "frame_analysis_report.txt")
    save_report_to_file(reports, summary, output_txt)


# if __name__ == "__main__":
#     JSON_DIR = "/hdd1/thinhnv/evidence_raw_video_cut_h265/HM05/linfox_DCBD-192_168_253_9"
#     reports, summary = analyze_folder(JSON_DIR, "Test_Fullflow_v2.5.3.0")
#     print_report(reports, summary)
