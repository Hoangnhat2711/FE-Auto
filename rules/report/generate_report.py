import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.gridspec as gridspec
import numpy as np
from datetime import datetime
import os
import json
import glob
from os import path as osp

# Use a non-interactive backend for matplotlib
matplotlib.use('Agg')

# Set style for better-looking charts
plt.style.use('seaborn-v0_8-darkgrid')

# Default path to rules configuration
DEFAULT_RULES_CONFIG_DIR = '/ssd1/thinhnv/LFVN/configs/rules_json'

# Event type mapping for display names
map_event_type = {
    "MHE01": "MHE01 - COLLISION",
    "HM05": "HM05 - NWALKWAY",
    "HM07": "HM07 - SIT2M",
    "MHE03": "MHE03 - MCROSSR",
    "MHE04": "MHE04 - MOV8PALLETS",
    "MHE10": "MHE10 - LOADHIGH",
    "PL03": "PL03 - PALLETWRONG",
}

# Function to load camera-rule mapping from config files
def load_camera_rule_mapping(rules_config_dir):
    """Load all rule configurations and build camera-rule mapping"""
    camera_rule_map = {}  # camera_name -> list of rules
    rule_camera_map = {}  # rule -> list of cameras

    # Find all JSON files in the rules config directory
    json_files = glob.glob(os.path.join(rules_config_dir, '*.json'))

    for json_file in json_files:
        # Extract rule name from filename (e.g., MHE01.json -> MHE01)
        rule_name = os.path.splitext(os.path.basename(json_file))[0]

        try:
            with open(json_file, 'r') as f:
                config = json.load(f)

            # Get list of cameras for this rule
            cameras = list(config.keys())
            rule_camera_map[rule_name] = cameras

            # Update camera_rule_map
            for camera in cameras:
                if camera not in camera_rule_map:
                    camera_rule_map[camera] = []
                camera_rule_map[camera].append(rule_name)
        except Exception as e:
            print(f"Warning: Could not load {json_file}: {e}")

    return camera_rule_map, rule_camera_map

# Global variables for camera-rule mapping (will be set by main function)
camera_rule_map = {}
rule_camera_map = {}
timestamp = ""

# ============= FUNCTION TO GENERATE REPORT FOR A SUBSET OF DATA =============

def generate_report(data_df, report_name, folder_path, is_overall_summary=False, excel_name = ""):
    """Generate report and charts for a given dataset"""

    os.makedirs(folder_path, exist_ok=True)

    # Skip if no data
    if len(data_df) == 0:
        print(f"No data for {report_name}, skipping...")
        return
    # ============= DATA ANALYSIS =============

    # 1. Total number of videos
    total_videos = len(data_df)

    # 2. Number and rate of Approve/Reject
    approve_reject_counts = data_df['Provider AI result'].value_counts()
    approve_count = approve_reject_counts.get('Approve', 0)
    reject_count = approve_reject_counts.get('Reject', 0)
    approve_rate = (approve_count / total_videos) * 100 if total_videos > 0 else 0
    reject_rate = (reject_count / total_videos) * 100 if total_videos > 0 else 0

    # 3. Events by camera
    events_by_camera = data_df.groupby('Camera name')['Event Type'].count().sort_values(ascending=False)
    events_rate_by_camera = (events_by_camera / total_videos) * 100

    # 4. Accuracy by camera (Approve rate per camera)
    camera_accuracy = data_df.groupby('Camera name')['Provider AI result'].apply(
        lambda x: (x == 'Approve').sum() / len(x) * 100 if len(x) > 0 else 0
    )
    # Sort camera_accuracy by the same order as events_by_camera (by video count)
    camera_accuracy = camera_accuracy.reindex(events_by_camera.index)

    # 5. Event type distribution
    event_type_counts = data_df['Event Type'].value_counts().sort_values(ascending=False)
    event_type_rates = (event_type_counts / total_videos) * 100

    # 6. Reasons in rejected videos
    rejected_df = data_df[data_df['Provider AI result'] == 'Reject']
    reason_counts = rejected_df['Reason'].value_counts().sort_values(ascending=False)
    reason_rates = (reason_counts / reject_count) * 100 if reject_count > 0 else pd.Series()

    # ============= GENERATE TEXT REPORT =============

    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append(f"VIDEO ANALYSIS REPORT - {report_name}")
    report_lines.append(f"Generated: {timestamp}")
    report_lines.append("=" * 80)
    report_lines.append("")

    # Section 1: Overview
    report_lines.append("1. OVERVIEW")
    report_lines.append("-" * 80)
    report_lines.append(f"Total Number of Videos: {total_videos}")
    report_lines.append("")

    # Section 2: Approve/Reject Statistics
    report_lines.append("2. APPROVAL STATISTICS")
    report_lines.append("-" * 80)
    report_lines.append(f"Approved Videos: {approve_count} ({approve_rate:.2f}%)")
    report_lines.append(f"Rejected Videos: {reject_count} ({reject_rate:.2f}%)")
    report_lines.append("")

    # Section 3: Event Distribution
    report_lines.append("3. EVENT TYPE DISTRIBUTION")
    report_lines.append("-" * 80)
    for event_type, count in event_type_counts.items():
        rate = event_type_rates[event_type]
        report_lines.append(f"{event_type}: {count} videos ({rate:.2f}%)")
    report_lines.append("")

    # Section 4: Camera Statistics
    report_lines.append("4. STATISTICS BY CAMERA")
    report_lines.append("-" * 80)
    for camera in events_by_camera.index:
        count = events_by_camera[camera]
        rate = events_rate_by_camera[camera]
        accuracy = camera_accuracy[camera]
        report_lines.append(f"\nCamera: {camera}")
        report_lines.append(f"  Number of Videos: {count} ({rate:.2f}%)")
        report_lines.append(f"  Approval Rate (Accuracy): {accuracy:.2f}%")
    report_lines.append("")

    # Section 5: Rejection Reasons
    report_lines.append("5. REJECTION REASONS")
    report_lines.append("-" * 80)
    if len(reason_counts) > 0:
        for reason, count in reason_counts.items():
            rate = reason_rates[reason]
            report_lines.append(f"{reason}: {count} videos ({rate:.2f}% of rejected)")
    else:
        report_lines.append("No rejected videos found.")
    report_lines.append("")

    # Section 6: Camera-Rule Matrix (only for Overall Summary)
    if is_overall_summary:
        report_lines.append("6. CAMERA-RULE MATRIX")
        report_lines.append("-" * 80)
        report_lines.append("This table shows which cameras are configured to run which rules,")
        report_lines.append("along with the number and percentage of events detected.")
        report_lines.append("")

        # Get all unique cameras and rules from the data
        all_cameras = sorted(data_df['Camera name'].unique())
        all_rules = sorted(data_df['Event Type'].unique())

        # Create matrix data
        matrix_data = []
        for rule in all_rules:
            row_data = {'Rule': rule}
            rule_df = data_df[data_df['Event Type'] == rule]

            for camera in all_cameras:
                # Check if this camera is configured for this rule
                if camera in rule_camera_map.get(rule, []):
                    # Count events for this camera-rule combination
                    camera_rule_df = rule_df[rule_df['Camera name'] == camera]
                    count = len(camera_rule_df)
                    percentage = (count / len(data_df) * 100) if len(data_df) > 0 else 0
                    row_data[camera] = f"{count} ({percentage:.2f}%)"
                else:
                    row_data[camera] = "-"

            matrix_data.append(row_data)

        # Format the table
        # Print header
        camera_short_names = [cam.replace('linfox_DCBD-', '').replace('linfox_DCBN-', '') for cam in all_cameras]
        max_rule_len = max([len(rule) for rule in all_rules] + [10])

        # Only show cameras that have events in the dataset
        active_cameras = [cam for cam in all_cameras if len(data_df[data_df['Camera name'] == cam]) > 0]
        active_camera_short_names = [cam.replace('linfox_DCBD-', '').replace('linfox_DCBN-', '') for cam in active_cameras]

        if len(active_cameras) <= 10:
            # If there are 10 or fewer cameras, show a detailed table
            header = f"{'Rule':<{max_rule_len}} | " + " | ".join([f"{cam:>18}" for cam in active_camera_short_names])
            report_lines.append(header)
            report_lines.append("-" * len(header))

            for rule in all_rules:
                rule_df = data_df[data_df['Event Type'] == rule]
                row = f"{rule:<{max_rule_len}} | "

                for camera in active_cameras:
                    if camera in rule_camera_map.get(rule, []):
                        camera_rule_df = rule_df[rule_df['Camera name'] == camera]
                        count = len(camera_rule_df)
                        percentage = (count / len(data_df) * 100) if len(data_df) > 0 else 0
                        cell_value = f"{count} ({percentage:.1f}%)"
                    else:
                        cell_value = "-"
                    row += f"{cell_value:>18} | "

                report_lines.append(row)
        else:
            # If too many cameras, show summary statistics instead
            report_lines.append("Summary by Rule:")
            for rule in all_rules:
                rule_df = data_df[data_df['Event Type'] == rule]
                report_lines.append(f"\n{rule}:")

                # Get cameras configured for this rule
                configured_cameras = rule_camera_map.get(rule, [])
                active_configured = [cam for cam in configured_cameras if cam in all_cameras]

                report_lines.append(f"  Total configured cameras: {len(configured_cameras)}")
                report_lines.append(f"  Active cameras (with events): {len(active_configured)}")
                report_lines.append(f"  Total events: {len(rule_df)} ({len(rule_df)/len(data_df)*100:.2f}%)")

                # Show top 5 cameras by event count
                camera_counts = rule_df['Camera name'].value_counts().head(5)
                if len(camera_counts) > 0:
                    report_lines.append(f"  Top cameras:")
                    for cam, count in camera_counts.items():
                        cam_short = cam.replace('linfox_DCBD-', '').replace('linfox_DCBN-', '')
                        percentage = (count / len(rule_df) * 100) if len(rule_df) > 0 else 0
                        report_lines.append(f"    - {cam_short}: {count} events ({percentage:.1f}% of {rule})")

        report_lines.append("")

    report_lines.append("=" * 80)
    report_lines.append("END OF REPORT")
    report_lines.append("=" * 80)

    # Save text report
    # report_text = "\n".join(report_lines)
    # report_file = os.path.join(folder_path, 'report.txt')
    # with open(report_file, 'w', encoding='utf-8') as f:
    #     f.write(report_text)

    # print(f"Text report saved to: {report_file}")

    # ============= GENERATE CHARTS =============

    # Calculate dynamic figure height based on number of cameras and reasons
    num_cameras = len(events_by_camera)
    num_reasons = len(reason_counts)

    # Base height + extra height for cameras and reasons
    base_height = 12
    camera_height = max(6, num_cameras * 1)  # At least 6 inches, 0.5 inch per camera

    if is_overall_summary:
        # For overall summary: no rejection reasons chart, but add camera-rule matrix
        all_cameras_in_data = data_df['Camera name'].unique()
        # Limit to top 50 cameras if too many
        # if len(all_cameras_in_data) > 50:
        #     num_cameras_for_matrix = 50
        # else:
        num_cameras_for_matrix = len(all_cameras_in_data)
        matrix_height = max(16, num_cameras_for_matrix * 1)  # At least 16 inches, 0.5 inch per camera
        # Increase base height for larger top charts
        total_height = base_height * 1.5 + matrix_height
    else:
        # For individual event reports: include rejection reasons
        reason_height = max(6, num_reasons * 0.4)   # At least 6 inches, 0.4 inch per reason
        total_height = max(20, base_height + camera_height + reason_height)

    # Create a figure with multiple subplots
    fig = plt.figure(figsize=(24, total_height))

    if report_name in map_event_type:
        report_name = map_event_type[report_name]
    fig.suptitle(f'Video Analysis Report - {report_name}', fontsize=20, fontweight='bold', y=0.998)

    # Use GridSpec for better layout control
    if is_overall_summary:
        # For overall summary: top area for 6 charts, large bottom area for matrix
        gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[2.5, 2], hspace=0.4)
        gs_top = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[0], hspace=0.5, wspace=0.4)

        # Chart 1: Total Videos (top left)
        ax1 = fig.add_subplot(gs_top[0, 0])
    else:
        # Chart 1: Total Videos (top left)
        ax1 = plt.subplot(3, 3, 1)
    ax1.text(0.5, 0.5, f'{total_videos}', ha='center', va='center',
             fontsize=60, fontweight='bold', color='#2E86AB')
    ax1.text(0.5, 0.15, 'Total Videos', ha='center', va='center',
             fontsize=16, fontweight='bold')
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis('off')
    ax1.set_facecolor('#E8F4F8')

    # Chart 2: Approve/Reject Pie Chart (top middle)
    if is_overall_summary:
        ax2 = fig.add_subplot(gs_top[0, 1])
    else:
        ax2 = plt.subplot(3, 3, 2)
    if approve_count > 0 or reject_count > 0:
        colors = ['#06D6A0', '#EF476F']
        wedges, texts, autotexts = ax2.pie([approve_count, reject_count],
                                             labels=['Approve', 'Reject'],
                                             autopct='%1.1f%%',
                                             colors=colors,
                                             startangle=90,
                                             textprops={'fontsize': 12, 'fontweight': 'bold'})
        ax2.set_title('Approval vs Rejection Rate', fontsize=14, fontweight='bold', pad=20)
    else:
        ax2.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=16, transform=ax2.transAxes)
        ax2.axis('off')

    # Chart 3: Approve/Reject Bar Chart (top right)
    if is_overall_summary:
        ax3 = fig.add_subplot(gs_top[0, 2])
    else:
        ax3 = plt.subplot(3, 3, 3)
    colors = ['#06D6A0', '#EF476F']
    bars = ax3.bar(['Approve', 'Reject'], [approve_count, reject_count], color=colors, alpha=0.8)
    ax3.set_ylabel('Number of Videos', fontsize=12, fontweight='bold')
    ax3.set_title('Approve vs Reject Count', fontsize=14, fontweight='bold', pad=20)
    ax3.grid(axis='y', alpha=0.3)
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                 f'{int(height)}',
                 ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Chart 4: Events by Camera (middle left)
    if is_overall_summary:
        ax4 = fig.add_subplot(gs_top[1, 0])
    else:
        ax4 = plt.subplot(3, 3, 4)
    if len(events_by_camera) > 0:
        camera_names_short = [name.replace('linfox_DCBD-', '').replace('_', ' ') for name in events_by_camera.index]
        bars = ax4.barh(range(len(camera_names_short)), events_by_camera.values, color='#118AB2', alpha=0.8, height=0.7)
        ax4.set_yticks(range(len(camera_names_short)))
        ax4.set_yticklabels(camera_names_short, fontsize=11)
        ax4.set_xlabel('Number of Videos', fontsize=13, fontweight='bold')
        ax4.set_ylabel('Camera', fontsize=13, fontweight='bold')
        ax4.set_title('Number of Videos by Camera', fontsize=15, fontweight='bold', pad=20)
        ax4.grid(axis='x', alpha=0.3)
        ax4.invert_yaxis()  # Highest count at top
        ax4.tick_params(axis='y', which='major', pad=5)
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax4.text(width, bar.get_y() + bar.get_height()/2.,
                     f' {int(width)}',
                     ha='left', va='center', fontsize=11, fontweight='bold')
    else:
        ax4.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=16, transform=ax4.transAxes)
        ax4.axis('off')

    # Chart 5: Accuracy by Camera (middle middle)
    if is_overall_summary:
        ax5 = fig.add_subplot(gs_top[1, 1])
    else:
        ax5 = plt.subplot(3, 3, 5)
    if len(camera_accuracy) > 0:
        camera_names_short = [name.replace('linfox_DCBD-', '').replace('_', ' ') for name in camera_accuracy.index]
        colors_accuracy = ['#06D6A0' if val >= 50 else '#FFD166' if val >= 30 else '#EF476F'
                           for val in camera_accuracy.values]
        bars = ax5.barh(range(len(camera_names_short)), camera_accuracy.values, color=colors_accuracy, alpha=0.8, height=0.7)
        ax5.set_yticks(range(len(camera_names_short)))
        ax5.set_yticklabels(camera_names_short, fontsize=11)
        ax5.set_xlabel('Accuracy (%)', fontsize=13, fontweight='bold')
        ax5.set_ylabel('Camera', fontsize=13, fontweight='bold')
        ax5.set_title('Approval Rate (Accuracy) by Camera', fontsize=15, fontweight='bold', pad=20)
        ax5.set_xlim(0, 100)
        ax5.grid(axis='x', alpha=0.3)
        ax5.invert_yaxis()  # Highest accuracy at top
        ax5.tick_params(axis='y', which='major', pad=5)
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax5.text(width + 2, bar.get_y() + bar.get_height()/2.,
                     f'{width:.1f}%',
                     ha='left', va='center', fontsize=11, fontweight='bold')
    else:
        ax5.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=16, transform=ax5.transAxes)
        ax5.axis('off')

    # Chart 6: Event Type Distribution (middle right)
    if is_overall_summary:
        ax6 = fig.add_subplot(gs_top[1, 2])
    else:
        ax6 = plt.subplot(3, 3, 6)
    if len(event_type_counts) > 0:
        event_colors = plt.cm.Set3(np.linspace(0, 1, len(event_type_counts)))
        bars = ax6.bar(range(len(event_type_counts)), event_type_counts.values,
                       color=event_colors, alpha=0.8)
        ax6.set_xticks(range(len(event_type_counts)))
        ax6.set_xticklabels(event_type_counts.index, rotation=45, ha='right', fontsize=10)
        ax6.set_ylabel('Number of Videos', fontsize=12, fontweight='bold')
        ax6.set_title('Event Type Distribution', fontsize=14, fontweight='bold', pad=20)
        ax6.grid(axis='y', alpha=0.3)
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height,
                     f'{int(height)}',
                     ha='center', va='bottom', fontsize=9, fontweight='bold')
    else:
        ax6.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=16, transform=ax6.transAxes)
        ax6.axis('off')

    # Chart 7: Rejection Reasons (bottom - spanning 3 columns) - IMPROVED READABILITY
    # Skip for Overall Summary, only show for individual event type reports
    if not is_overall_summary:
        ax7 = plt.subplot(3, 1, 3)
        if len(reason_counts) > 0:
            # Shorten reasons for better readability
            reason_labels = []
            max_length = 60
            for reason in reason_counts.index:
                reason_str = str(reason)
                if len(reason_str) > max_length:
                    # Truncate with ellipsis
                    reason_labels.append(reason_str[:max_length] + '...')
                else:
                    reason_labels.append(reason_str)

            reason_colors = plt.cm.Reds(np.linspace(0.4, 0.8, len(reason_counts)))
            bars = ax7.barh(range(len(reason_labels)), reason_counts.values, color=reason_colors, alpha=0.8, height=0.7)
            ax7.set_yticks(range(len(reason_labels)))
            ax7.set_yticklabels(reason_labels, fontsize=12)
            ax7.set_xlabel('Number of Videos', fontsize=14, fontweight='bold')
            ax7.set_ylabel('Rejection Reason', fontsize=14, fontweight='bold')
            ax7.set_title('Number of Videos by Rejection Reason', fontsize=16, fontweight='bold', pad=20)
            ax7.grid(axis='x', alpha=0.3)
            ax7.invert_yaxis()  # Highest count at top
            # Adjust y-axis to prevent label overlap
            ax7.tick_params(axis='y', which='major', pad=5)

            # Add value labels and percentages
            for i, bar in enumerate(bars):
                width = bar.get_width()
                percentage = reason_rates.values[i]
                ax7.text(width, bar.get_y() + bar.get_height()/2.,
                         f' {int(width)} ({percentage:.1f}%)',
                         ha='left', va='center', fontsize=12, fontweight='bold')
        else:
            ax7.text(0.5, 0.5, 'No rejection reasons found',
                     ha='center', va='center', fontsize=16, transform=ax7.transAxes)
            ax7.axis('off')

    # Chart 8: Camera-Rule Matrix Heatmap (only for Overall Summary)
    if is_overall_summary:
        # Use the bottom section of GridSpec for the matrix
        ax8 = fig.add_subplot(gs[1])

        # Get all unique cameras and rules from the data
        all_cameras_in_data = sorted(data_df['Camera name'].unique())
        all_rules_in_data = sorted(data_df['Event Type'].unique())

        # Limit to top cameras by event count if too many
        if len(all_cameras_in_data) > 50:
            top_cameras = data_df['Camera name'].value_counts().head(50).index.tolist()
            all_cameras_in_data = sorted(top_cameras)

        # Create matrix for heatmap (SWAPPED: rows=cameras, cols=rules)
        matrix = []
        for camera in all_cameras_in_data:
            row = []
            camera_df = data_df[data_df['Camera name'] == camera]

            for rule in all_rules_in_data:
                # Check if this camera is configured for this rule
                if camera in rule_camera_map.get(rule, []):
                    # Count events for this camera-rule combination
                    camera_rule_df = camera_df[camera_df['Event Type'] == rule]
                    count = len(camera_rule_df)
                    row.append(count)
                else:
                    # Camera not configured for this rule
                    row.append(-1)  # Use -1 to indicate not configured

            matrix.append(row)

        matrix = np.array(matrix)

        # Create alternating row colors instead of value-based heatmap
        # Create a color matrix where each row alternates between two colors
        from matplotlib.colors import ListedColormap
        import matplotlib.patches as mpatches

        # Define alternating colors (light blue and lighter blue)
        color1 = np.array([0.85, 0.92, 0.98, 1.0])  # Very light blue
        color2 = np.array([0.70, 0.85, 0.95, 1.0])  # Light blue
        gray_color = np.array([0.85, 0.85, 0.85, 1.0])  # Gray for not configured

        # Create RGB array for all cells based on row index
        color_matrix = np.zeros((len(all_cameras_in_data), len(all_rules_in_data), 4))

        for i in range(len(all_cameras_in_data)):
            for j in range(len(all_rules_in_data)):
                if matrix[i, j] == -1:
                    # Gray for not configured
                    color_matrix[i, j] = gray_color
                else:
                    # Alternating row color
                    if i % 2 == 0:
                        color_matrix[i, j] = color1
                    else:
                        color_matrix[i, j] = color2

        # Display the color matrix
        im = ax8.imshow(color_matrix, aspect='auto', interpolation='nearest')

        # Set ticks and labels - SWAPPED AXES
        # X-axis: Rules
        ax8.set_xticks(range(len(all_rules_in_data)))
        ax8.set_xticklabels(all_rules_in_data, rotation=0, ha='center', fontsize=13, fontweight='bold')

        # Y-axis: Full camera names
        ax8.set_yticks(range(len(all_cameras_in_data)))
        ax8.set_yticklabels(all_cameras_in_data, fontsize=9)

        # Remove tick marks but keep labels
        ax8.tick_params(axis='both', which='both', length=0)

        ax8.set_xlabel('Rule / Event Type', fontsize=14, fontweight='bold', labelpad=10)
        ax8.set_ylabel('Camera', fontsize=14, fontweight='bold', labelpad=10)
        ax8.set_title('Camera-Rule Matrix\n(Gray cells = Camera not configured for rule)',
                      fontsize=16, fontweight='bold', pad=20)

        # No colorbar needed for alternating row colors

        # Add text annotations for counts (for all cells with counts >= 0)
        # Note: i is now camera index, j is now rule index (swapped)
        for i in range(len(all_cameras_in_data)):
            for j in range(len(all_rules_in_data)):
                if matrix[i, j] >= 0:  # Show count for all configured cameras
                    # Use dark blue text for better readability on light blue backgrounds
                    ax8.text(j, i, int(matrix[i, j]), ha='center', va='center',
                            color='#003366', fontsize=10, fontweight='bold')

    # Apply tight_layout only for non-overall summary reports
    if not is_overall_summary:
        plt.tight_layout(rect=[0, 0, 1, 0.99])

    name_chart = 'charts.png'
    if excel_name:
        name_chart = excel_name + ".png"
    chart_file = os.path.join(folder_path, name_chart)
    plt.savefig(chart_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Charts saved to: {chart_file}")


# ============= MAIN FUNCTION FOR GENERATING REPORTS =============

def generate_analysis_reports(
    excel_file_path,
    rules_config_dir=DEFAULT_RULES_CONFIG_DIR,
    output_path='reports',
    event_type='all'
):
    """
    Generate analysis reports for video events

    Parameters:
    -----------
    excel_file_path : str
        Path to the Excel file with labeled data
    rules_config_dir : str, optional
        Path to rules configuration JSON files directory
        Default: '/ssd1/thinhnv/LFVN/configs/rules_json'
    output_path : str, optional
        Output directory path. If exists, will create output1, output2, etc.
        Default: 'reports'
    event_type : str, optional
        Event type to generate report for ('all' for all types, or specific event like 'MHE01')
        Default: 'all'

    Returns:
    --------
    str
        Path to the generated reports directory
    """
    global camera_rule_map, rule_camera_map, timestamp

    # Handle output path collision - create numbered versions if exists
    # base_output_path = output_path
    # counter = 1
    # while os.path.exists(output_path):
    #     output_path = f"{base_output_path}{counter}"
    #     counter += 1

    # Create output directory
    os.makedirs(output_path, exist_ok=True)
    print(f"Output directory: {output_path}")

    # Load camera-rule mapping
    print("\nLoading camera-rule mapping from configs...")
    camera_rule_map, rule_camera_map = load_camera_rule_mapping(rules_config_dir)
    print(f"Loaded {len(rule_camera_map)} rules and {len(camera_rule_map)} cameras")

    # Read the Excel file
    print(f"\nReading data from: {excel_file_path}")
    df = pd.read_excel(excel_file_path)
    excel_name = osp.basename(excel_file_path).split(".")[0]

    # Clean column names (remove trailing spaces)
    df.columns = df.columns.str.strip()
    print(f"Loaded {len(df)} records")

    # Get current timestamp for report
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Filter by event type if specified
    if event_type != 'all':
        print(f"\nFiltering for event type: {event_type}")
        df = df[df['Event Type'] == event_type]
        if len(df) == 0:
            print(f"ERROR: No data found for event type '{event_type}'")
            return None
        print(f"Filtered to {len(df)} records")

        print("\n" + "="*80)
        print("GENERATING OVERALL SUMMARY REPORT")
        print("="*80)
        # def generate_report(data_df, report_name, folder_path, is_overall_summary=False, excel_name = ""):
        # def generate_report(data_df, report_name, folder_path, is_overall_summary=False, excel_name = ""):
        generate_report(data_df=df,  report_name=event_type,folder_path= output_path, is_overall_summary=False, excel_name = excel_name)

    # ============= GENERATE REPORTS BY EVENT TYPE =============

    if event_type == 'all':
        print("\n" + "="*80)
        print("GENERATING REPORTS BY EVENT TYPE")
        print("="*80)

        generate_report(df, "Overall Summary", os.path.join(output_path, "00_Overall_Summary"), is_overall_summary=True)
        # event_types = df['Event Type'].unique()
        # for i, evt_type in enumerate(sorted(event_types), start=1):
        #     print(f"\nProcessing Event Type {i}/{len(event_types)}: {evt_type}")
        #     event_df = df[df['Event Type'] == evt_type]
        #     folder_name = f"{i:02d}_{evt_type.replace('/', '_').replace(' ', '_')}"
        #     folder_path = os.path.join(output_path, folder_name)
        #     generate_report(event_df, evt_type, folder_path)

    # ============= FINAL SUMMARY =============

    print("\n" + "="*80)
    print("REPORT GENERATION COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\nAll reports saved in: {output_path}/")
    print(f"\nGenerated reports:")
    print(f"  - Overall Summary: {output_path}/00_Overall_Summary/")

    if event_type == 'all':
        event_types = df['Event Type'].unique()
        for i, evt_type in enumerate(sorted(event_types), start=1):
            folder_name = f"{i:02d}_{evt_type.replace('/', '_').replace(' ', '_')}"
            print(f"  - {evt_type}: {output_path}/{folder_name}/")

    print(f"\nEach folder contains:")
    print(f"  - report.txt: Detailed text report")
    print(f"  - charts.png: Visual charts")

    print(f"\nOverall Summary:")
    print(f"  Total Videos: {len(df)}")
    total_approve = (df['Provider AI result'] == 'Approve').sum()
    total_reject = (df['Provider AI result'] == 'Reject').sum()
    print(f"  Approved: {total_approve} ({total_approve/len(df)*100:.2f}%)")
    print(f"  Rejected: {total_reject} ({total_reject/len(df)*100:.2f}%)")

    if event_type == 'all':
        event_types = df['Event Type'].unique()
        print(f"  Event Types: {len(event_types)}")

    return output_path


# ============= RUN AS SCRIPT =============

# if __name__ == "__main__":
#     # Default parameters when run as script
#     excel_file = 'LFVN_06-10_20-10_Labled_new.xlsx'
#     rules_config = DEFAULT_RULES_CONFIG_DIR
#     output_dir = 'reports'
#     evt_type = 'MHE01'

#     # Generate reports
#     generate_analysis_reports(
#         excel_file_path=excel_file,
#         rules_config_dir=rules_config,
#         output_path=output_dir,
#         event_type=evt_type
#     )
