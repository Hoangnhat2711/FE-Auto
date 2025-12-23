#!/usr/bin/env python3
"""
Comparison Dashboard Generator for Video Analysis

This module generates comparison dashboards to show improvements
after modifying rule configurations.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from datetime import datetime
import os
import shutil

# Use non-interactive backend
import matplotlib
matplotlib.use('Agg')
plt.style.use('seaborn-v0_8-darkgrid')

# Event type mapping
map_event_type = {
    "MHE01": "MHE01 - COLLISION",
    "HM05": "HM05 - NWALKWAY",
    "HM07": "HM07 - SIT2M",
    "MHE03": "MHE03 - MCROSSR",
    "MHE04": "MHE04 - MOV8PALLETS",
    "MHE10": "MHE10 - LOADHIGH",
    "PL03": "PL03 - PALLETWRONG",
}


def generate_comparison_dashboard(
    excel_file_before,
    excel_file_after,
    event_type='all',
    output_path='comparison_dashboard'
):
    """
    Generate comparison dashboard for before/after rule improvements

    Parameters:
    -----------
    excel_file_before : str
        Path to Excel file with data BEFORE rule improvements
    excel_file_after : str
        Path to Excel file with data AFTER rule improvements
    event_type : str, optional
        Event type to compare ('all' for all types, or specific event like 'MHE01')
        Default: 'all'
    output_path : str, optional
        Output directory path. If exists, will create output1, output2, etc.
        Default: 'comparison_dashboard'

    Returns:
    --------
    str
        Path to the generated dashboard directory
    """

    # Handle output path collision
    # base_output_path = output_path
    # counter = 1
    # while os.path.exists(output_path):
    #     output_path = f"{base_output_path}{counter}"
    #     counter += 1

    os.makedirs(output_path, exist_ok=True)
    print(f"Output directory: {output_path}")

    # Copy Excel files to output directory
    # print(f"\nCopying Excel files to output directory...")
    # before_copy = os.path.join(output_path, 'data_before.xlsx')
    # after_copy = os.path.join(output_path, 'data_after.xlsx')
    # shutil.copy2(excel_file_before, before_copy)
    # shutil.copy2(excel_file_after, after_copy)
    # print(f"Copied: {excel_file_before} -> {before_copy}")
    # print(f"Copied: {excel_file_after} -> {after_copy}")

    # Read both Excel files
    print(f"\nReading BEFORE data from: {excel_file_before}")
    df_before = pd.read_excel(excel_file_before)
    df_before.columns = df_before.columns.str.strip()
    print(f"Loaded {len(df_before)} records (BEFORE)")

    print(f"\nReading AFTER data from: {excel_file_after}")
    df_after = pd.read_excel(excel_file_after)
    df_after.columns = df_after.columns.str.strip()
    print(f"Loaded {len(df_after)} records (AFTER)")

    # Filter by event type if specified
    if event_type != 'all':
        print(f"\nFiltering for event type: {event_type}")
        df_before = df_before[df_before['Event Type'] == event_type]
        df_after = df_after[df_after['Event Type'] == event_type]

        if len(df_before) == 0 or len(df_after) == 0:
            print(f"ERROR: No data found for event type '{event_type}' in one or both files")
            return None

        print(f"Filtered BEFORE: {len(df_before)} records")
        print(f"Filtered AFTER: {len(df_after)} records")

    # Generate comparison dashboard
    print("\n" + "="*80)
    print("GENERATING COMPARISON DASHBOARD")
    print("="*80)

    _generate_comparison_charts(df_before, df_after, event_type, output_path)
    _generate_comparison_report(df_before, df_after, event_type, output_path)

    print("\n" + "="*80)
    print("COMPARISON DASHBOARD COMPLETED!")
    print("="*80)
    print(f"\nDashboard saved in: {output_path}/")
    print(f"\nGenerated files:")
    print(f"  - comparison_dashboard.png: Visual comparison charts")
    print(f"  - comparison_report.txt: Detailed comparison statistics")
    print(f"  - data_before.xlsx: Copy of BEFORE data")
    print(f"  - data_after.xlsx: Copy of AFTER data")

    return output_path


def _generate_comparison_report(df_before, df_after, event_type, output_path):
    """Generate text comparison report"""

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Calculate statistics for BEFORE
    total_before = len(df_before)
    approve_before = (df_before['Provider AI result'] == 'Approve').sum()
    reject_before = (df_before['Provider AI result'] == 'Reject').sum()
    approve_rate_before = (approve_before / total_before * 100) if total_before > 0 else 0
    reject_rate_before = (reject_before / total_before * 100) if total_before > 0 else 0

    # Calculate statistics for AFTER
    total_after = len(df_after)
    approve_after = (df_after['Provider AI result'] == 'Approve').sum()
    reject_after = (df_after['Provider AI result'] == 'Reject').sum()
    approve_rate_after = (approve_after / total_after * 100) if total_after > 0 else 0
    reject_rate_after = (reject_after / total_after * 100) if total_after > 0 else 0

    # Calculate improvements
    approve_improvement = approve_rate_after - approve_rate_before
    reject_improvement = reject_rate_before - reject_rate_after  # Positive means less rejection

    # Generate report
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("COMPARISON DASHBOARD REPORT")
    report_lines.append(f"Generated: {timestamp}")
    report_lines.append("=" * 80)
    report_lines.append("")

    # Section 1: Overview
    report_lines.append("1. OVERVIEW")
    report_lines.append("-" * 80)
    report_lines.append(f"Event Type: {event_type if event_type != 'all' else 'All Events'}")
    report_lines.append(f"BEFORE: {total_before} videos")
    report_lines.append(f"AFTER:  {total_after} videos")
    report_lines.append("")

    # Section 2: Approval Statistics Comparison
    report_lines.append("2. APPROVAL STATISTICS")
    report_lines.append("-" * 80)
    report_lines.append(f"{'Metric':<30} {'BEFORE':<20} {'AFTER':<20} {'CHANGE':<15}")
    report_lines.append("-" * 80)
    report_lines.append(f"{'Approved Videos':<30} {approve_before} ({approve_rate_before:.2f}%){'':<6} {approve_after} ({approve_rate_after:.2f}%){'':<6} {approve_improvement:+.2f}%")
    report_lines.append(f"{'Rejected Videos':<30} {reject_before} ({reject_rate_before:.2f}%){'':<6} {reject_after} ({reject_rate_after:.2f}%){'':<6} {-reject_improvement:+.2f}%")
    report_lines.append("")

    # Section 3: Improvement Summary
    report_lines.append("3. IMPROVEMENT SUMMARY")
    report_lines.append("-" * 80)
    if approve_improvement > 0:
        report_lines.append(f"✓ Approval rate IMPROVED by {approve_improvement:.2f}%")
    elif approve_improvement < 0:
        report_lines.append(f"✗ Approval rate DECREASED by {abs(approve_improvement):.2f}%")
    else:
        report_lines.append(f"→ Approval rate UNCHANGED")

    if reject_improvement > 0:
        report_lines.append(f"✓ Rejection rate IMPROVED (reduced) by {reject_improvement:.2f}%")
    elif reject_improvement < 0:
        report_lines.append(f"✗ Rejection rate WORSENED (increased) by {abs(reject_improvement):.2f}%")
    else:
        report_lines.append(f"→ Rejection rate UNCHANGED")
    report_lines.append("")

    # Section 4: By Camera Comparison (if not too many cameras)
    cameras_before = set(df_before['Camera name'].unique())
    cameras_after = set(df_after['Camera name'].unique())
    common_cameras = cameras_before.intersection(cameras_after)

    if len(common_cameras) > 0 and len(common_cameras) <= 20:
        report_lines.append("4. CAMERA-LEVEL COMPARISON")
        report_lines.append("-" * 80)
        report_lines.append(f"{'Camera':<40} {'BEFORE':<12} {'AFTER':<12} {'CHANGE':<12}")
        report_lines.append("-" * 80)

        for camera in sorted(common_cameras):
            camera_before = df_before[df_before['Camera name'] == camera]
            camera_after = df_after[df_after['Camera name'] == camera]

            acc_before = (camera_before['Provider AI result'] == 'Approve').sum() / len(camera_before) * 100 if len(camera_before) > 0 else 0
            acc_after = (camera_after['Provider AI result'] == 'Approve').sum() / len(camera_after) * 100 if len(camera_after) > 0 else 0
            change = acc_after - acc_before

            camera_short = camera.replace('linfox_DCBD-', '').replace('linfox_DCBN-', '')
            report_lines.append(f"{camera_short:<40} {acc_before:>6.1f}%{'':<5} {acc_after:>6.1f}%{'':<5} {change:>+6.1f}%")

        report_lines.append("")

    # Section 5: Rejection Reasons Comparison
    reasons_before = df_before[df_before['Provider AI result'] == 'Reject']['Reason'].value_counts()
    reasons_after = df_after[df_after['Provider AI result'] == 'Reject']['Reason'].value_counts()

    all_reasons = set(reasons_before.index).union(set(reasons_after.index))

    if len(all_reasons) > 0:
        report_lines.append("5. REJECTION REASONS COMPARISON")
        report_lines.append("-" * 80)
        report_lines.append(f"{'Reason':<50} {'BEFORE':<12} {'AFTER':<12}")
        report_lines.append("-" * 80)

        for reason in sorted(all_reasons):
            count_before = reasons_before.get(reason, 0)
            count_after = reasons_after.get(reason, 0)
            reason_str = str(reason)[:47] + "..." if len(str(reason)) > 50 else str(reason)
            report_lines.append(f"{reason_str:<50} {count_before:>6}{'':<6} {count_after:>6}")

        report_lines.append("")

    report_lines.append("=" * 80)
    report_lines.append("END OF REPORT")
    report_lines.append("=" * 80)

    # Save report
    # report_text = "\n".join(report_lines)
    # report_file = os.path.join(output_path, 'comparison_report.txt')
    # with open(report_file, 'w', encoding='utf-8') as f:
    #     f.write(report_text)

    # print(f"Comparison report saved to: {report_file}")


def _generate_comparison_charts(df_before, df_after, event_type, output_path):
    """Generate visual comparison charts"""

    # Calculate statistics
    total_before = len(df_before)
    total_after = len(df_after)

    approve_before = (df_before['Provider AI result'] == 'Approve').sum()
    reject_before = (df_before['Provider AI result'] == 'Reject').sum()
    approve_rate_before = (approve_before / total_before * 100) if total_before > 0 else 0
    reject_rate_before = (reject_before / total_before * 100) if total_before > 0 else 0

    approve_after = (df_after['Provider AI result'] == 'Approve').sum()
    reject_after = (df_after['Provider AI result'] == 'Reject').sum()
    approve_rate_after = (approve_after / total_after * 100) if total_after > 0 else 0
    reject_rate_after = (reject_after / total_after * 100) if total_after > 0 else 0

    # Create figure - increased height to accommodate rejection reasons chart
    fig = plt.figure(figsize=(24, 22))

    # Map event type to display name
    display_name = map_event_type.get(event_type, event_type) if event_type != 'all' else 'All Events'
    fig.suptitle(f'Comparison Dashboard - {display_name}\nBEFORE vs AFTER Rule Improvements',
                 fontsize=22, fontweight='bold', y=0.99)

    # Create GridSpec layout - 4 rows now to accommodate rejection reasons chart
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35,
                          height_ratios=[1, 1, 3])

    # Chart 1: Total Videos Comparison
    ax1 = fig.add_subplot(gs[0, 0])
    bars = ax1.bar(['BEFORE', 'AFTER'], [total_before, total_after], color=['#3498db', '#2ecc71'], alpha=0.8)
    ax1.set_ylabel('Number of Videos', fontsize=12, fontweight='bold')
    ax1.set_title('Total Videos', fontsize=14, fontweight='bold', pad=15)
    ax1.grid(axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                 f'{int(height)}', ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Chart 2: Approval Rate Comparison
    ax2 = fig.add_subplot(gs[0, 1])
    bars = ax2.bar(['BEFORE', 'AFTER'], [approve_rate_before, approve_rate_after],
                   color=['#3498db', '#2ecc71'], alpha=0.8)
    ax2.set_ylabel('Approval Rate (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Approval Rate Comparison', fontsize=14, fontweight='bold', pad=15)
    ax2.set_ylim(0, 100)
    ax2.grid(axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Add improvement arrow
    improvement = approve_rate_after - approve_rate_before
    arrow_color = '#27ae60' if improvement >= 0 else '#e74c3c'
    arrow_symbol = '▲' if improvement >= 0 else '▼'
    ax2.text(0.5, 0.95, f'{arrow_symbol} {abs(improvement):.1f}%',
             transform=ax2.transAxes, ha='center', va='top',
             fontsize=14, fontweight='bold', color=arrow_color)

    # Chart 3: Rejection Rate Comparison
    ax3 = fig.add_subplot(gs[0, 2])
    bars = ax3.bar(['BEFORE', 'AFTER'], [reject_rate_before, reject_rate_after],
                   color=['#e74c3c', '#f39c12'], alpha=0.8)
    ax3.set_ylabel('Rejection Rate (%)', fontsize=12, fontweight='bold')
    ax3.set_title('Rejection Rate Comparison', fontsize=14, fontweight='bold', pad=15)
    ax3.set_ylim(0, 100)
    ax3.grid(axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Add improvement arrow (for rejection, decrease is good)
    rejection_improvement = reject_rate_before - reject_rate_after
    arrow_color = '#27ae60' if rejection_improvement >= 0 else '#e74c3c'
    arrow_symbol = '▼' if rejection_improvement >= 0 else '▲'
    ax3.text(0.5, 0.95, f'{arrow_symbol} {abs(rejection_improvement):.1f}%',
             transform=ax3.transAxes, ha='center', va='top',
             fontsize=14, fontweight='bold', color=arrow_color)

    # Chart 4: Side-by-side Approve/Reject
    ax4 = fig.add_subplot(gs[0, 3])
    x = np.arange(2)
    width = 0.35

    bars1 = ax4.bar(x - width/2, [approve_before, approve_after], width,
                    label='Approved', color='#2ecc71', alpha=0.8)
    bars2 = ax4.bar(x + width/2, [reject_before, reject_after], width,
                    label='Rejected', color='#e74c3c', alpha=0.8)

    ax4.set_ylabel('Number of Videos', fontsize=13, fontweight='bold')
    ax4.set_title('Approve vs Reject: BEFORE and AFTER', fontsize=15, fontweight='bold', pad=20)
    ax4.set_xticks(x)
    ax4.set_xticklabels(['BEFORE', 'AFTER'], fontsize=12, fontweight='bold')
    ax4.legend(fontsize=12, loc='upper right')
    ax4.grid(axis='y', alpha=0.3)

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                     f'{int(height)}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Chart 5: Top 10 Cameras Comparison (if available)
    ax5 = fig.add_subplot(gs[1, :])

    # Get top cameras by total count in both datasets
    cameras_before_counts = df_before['Camera name'].value_counts()
    cameras_after_counts = df_after['Camera name'].value_counts()

    # Combine and get top 10
    all_cameras = set(cameras_before_counts.index).union(set(cameras_after_counts.index))
    camera_totals = {cam: cameras_before_counts.get(cam, 0) + cameras_after_counts.get(cam, 0)
                     for cam in all_cameras}
    top_cameras = sorted(camera_totals.items(), key=lambda x: x[1], reverse=True)
    top_camera_names = [cam[0] for cam in top_cameras[:10]]

    if len(top_camera_names) > 0:
        # Calculate approval rates for top cameras
        approval_rates_before = []
        approval_rates_after = []

        approval_numbers_before = []
        approval_numbers_after = []
        rejection_numbers_before = []
        rejection_numbers_after = []

        for camera in top_camera_names:
            cam_before = df_before[df_before['Camera name'] == camera]
            cam_after = df_after[df_after['Camera name'] == camera]

            n_aprrove_berore = (cam_before['Provider AI result'] == 'Approve').sum()
            n_aprrove_after = (cam_after['Provider AI result'] == 'Approve').sum()

            n_refect_before = (cam_before['Provider AI result'] == 'Reject').sum()
            n_refect_after = (cam_after['Provider AI result'] == 'Reject').sum()

            approval_numbers_before.append(n_aprrove_berore)
            approval_numbers_after.append(n_aprrove_after)
            rejection_numbers_before.append(n_refect_before)
            rejection_numbers_after.append(n_refect_after)

            # rate_before = (cam_before['Provider AI result'] == 'Approve').sum() / len(cam_before) * 100 if len(cam_before) > 0 else 0
            # rate_after = (cam_after['Provider AI result'] == 'Approve').sum() / len(cam_after) * 100 if len(cam_after) > 0 else 0

            # approval_rates_before.append(rate_before)
            # approval_rates_after.append(rate_after)

        # Shorten camera names
        camera_labels = [cam.replace('192_168_253_', '').replace('192_168_10_', '')
                        for cam in top_camera_names]

        x = np.arange(len(camera_labels))
        width = 0.2

        # Approve: màu xanh dương
        # bars1 = ax5.bar(x - 1.5 * width, approval_numbers_before, width,
        #                 label='Approve Before', color='#5DADE2', alpha=0.9)  # Xanh dương sáng
        # bars3 = ax5.bar(x + 0.5 * width, approval_numbers_after, width,
        #                 label='Approve After',  color='#1A5276', alpha=0.9)  # Xanh dương đậm

        # # Reject: màu đỏ cam (tránh xanh vì dễ nhầm với approve)
        # bars2 = ax5.bar(x - 0.5 * width, rejection_numbers_before, width,
        #                 label='Reject Before', color='#F1948A', alpha=0.9)   # Đỏ hồng nhạt
        # bars4 = ax5.bar(x + 1.5 * width, rejection_numbers_after, width,
        #                 label='Reject After',  color='#CB4335', alpha=0.9)   # Đỏ đậm

        # Approve – xanh lá
        bars1 = ax5.bar(
            x - 1.5 * width,
            approval_numbers_before,
            width,
            label='Approve Before',
            color='#05f56a',   # xanh lá đậm
            alpha=0.9
        )

        bars3 = ax5.bar(
            x + 0.5 * width,
            approval_numbers_after,
            width,
            label='Approve After',
            color='#46f28f',   # xanh lá nhạt
            alpha=0.9
        )

        # Reject – đỏ
        bars2 = ax5.bar(
            x - 0.5 * width,
            rejection_numbers_before,
            width,
            label='Reject Before',
            color='#fa0202',   # đỏ đậm
            alpha=0.9
        )

        bars4 = ax5.bar(
            x + 1.5 * width,
            rejection_numbers_after,
            width,
            label='Reject After',
            color='#f24646',   # đỏ nhạt
            alpha=0.9
        )


        ax5.set_ylabel('Approval Rate (%)', fontsize=13, fontweight='bold')
        ax5.set_title('Top 10 Cameras: Approval Rate Comparison', fontsize=15, fontweight='bold', pad=20)
        ax5.set_xlabel('Camera', fontsize=13, fontweight='bold')
        ax5.set_xticks(x)
        ax5.set_xticklabels(camera_labels, rotation=45, ha='right', fontsize=10)
        ax5.legend(fontsize=12, loc='upper right')
        # ax5.set_ylim(0, 100)
        ax5.grid(axis='y', alpha=0.3)

        # Add value labels
        # for bars in [bars1, bars2, bars3, bars4]:
        #     for bar in bars:
        #         height = bar.get_height()
        #         if height > 0:
        #             ax5.text(bar.get_x() + bar.get_width()/2., height,
        #                     f'{height:.0f}', ha='center', va='bottom', fontsize=6, fontweight='bold')
                            
        for i, bar in enumerate(bars1):  # Approve Before
            height = bar.get_height()
            if height > 0:
                total = approval_numbers_before[i] + rejection_numbers_before[i]
                pct = (height / total * 100) if total > 0 else 0
                ax5.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.0f}\n{pct:.0f}%', ha='center', va='bottom', fontsize=6, fontweight='bold')

        for i, bar in enumerate(bars2):  # Reject Before
            height = bar.get_height()
            if height > 0:
                total = approval_numbers_before[i] + rejection_numbers_before[i]
                pct = (height / total * 100) if total > 0 else 0
                ax5.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.0f}\n{pct:.0f}%', ha='center', va='bottom', fontsize=6, fontweight='bold')

        for i, bar in enumerate(bars3):  # Approve After
            height = bar.get_height()
            if height > 0:
                total = approval_numbers_after[i] + rejection_numbers_after[i]
                pct = (height / total * 100) if total > 0 else 0
                ax5.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.0f}\n{pct:.0f}%', ha='center', va='bottom', fontsize=6, fontweight='bold')

        for i, bar in enumerate(bars4):  # Reject After
            height = bar.get_height()
            if height > 0:
                total = approval_numbers_after[i] + rejection_numbers_after[i]
                pct = (height / total * 100) if total > 0 else 0
                ax5.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.0f}\n{pct:.0f}%', ha='center', va='bottom', fontsize=6, fontweight='bold')

    else:
        ax5.text(0.5, 0.5, 'No camera data available', ha='center', va='center',
                fontsize=16, transform=ax5.transAxes)
        ax5.axis('off')

    # Chart 6: Rejection Reasons Comparison
    ax6 = fig.add_subplot(gs[2, :])

    # Get rejection reasons from both datasets
    reasons_before = df_before[df_before['Provider AI result'] == 'Reject']['Reason'].value_counts()
    reasons_after = df_after[df_after['Provider AI result'] == 'Reject']['Reason'].value_counts()

    # Get all unique reasons
    all_reasons = set(reasons_before.index).union(set(reasons_after.index))

    if len(all_reasons) > 0:
        # Sort by total count (before + after) and get top 15
        reason_totals = {reason: reasons_before.get(reason, 0) + reasons_after.get(reason, 0)
                        for reason in all_reasons}
        top_reasons = sorted(reason_totals.items(), key=lambda x: x[1], reverse=True)[:15]
        top_reason_names = [r[0] for r in top_reasons]

        # Get counts and ratios for top reasons
        counts_before = [reasons_before.get(reason, 0) for reason in top_reason_names]
        counts_after = [reasons_after.get(reason, 0) for reason in top_reason_names]

        # Calculate ratios (percentage of total rejections)
        ratios_before = [(count / reject_before * 100) if reject_before > 0 else 0 for count in counts_before]
        ratios_after = [(count / reject_after * 100) if reject_after > 0 else 0 for count in counts_after]

        # Shorten reason names for display
        reason_labels = []
        for reason in top_reason_names:
            reason_str = str(reason)
            if len(reason_str) > 40:
                reason_labels.append(reason_str[:37] + '...')
            else:
                reason_labels.append(reason_str)

        x = np.arange(len(reason_labels))
        width = 0.45

        # Create grouped bar chart
        bars1 = ax6.barh(x + width/2, counts_before, width,
                        label=f'BEFORE ({reject_before} total)', color='#e74c3c', alpha=0.8)
        bars2 = ax6.barh(x - width/2, counts_after, width,
                        label=f'AFTER ({reject_after} total)', color='#f39c12', alpha=0.8)

        ax6.set_yticks(x)
        ax6.set_yticklabels(reason_labels, fontsize=9)
        ax6.set_xlabel('Number of Rejected Videos', fontsize=13, fontweight='bold')
        ax6.set_ylabel('Rejection Reason', fontsize=13, fontweight='bold')
        ax6.set_title('Top 15 Rejection Reasons: Count and Ratio Comparison',
                     fontsize=15, fontweight='bold', pad=20)
        ax6.legend(fontsize=11, loc='lower right')
        ax6.grid(axis='x', alpha=0.3)
        ax6.invert_yaxis()

        # Add value labels with counts and percentages
        for i, (bar_before, bar_after) in enumerate(zip(bars1, bars2)):
            # BEFORE labels
            width_before = bar_before.get_width()
            if width_before > 0:
                ax6.text(width_before, bar_before.get_y() + bar_before.get_height()/2.,
                        f' {int(width_before)} ({ratios_before[i]:.1f}%)',
                        ha='left', va='center', fontsize=8, fontweight='bold', color='#c0392b')

            # AFTER labels
            width_after = bar_after.get_width()
            if width_after > 0:
                ax6.text(width_after, bar_after.get_y() + bar_after.get_height()/2.,
                        f' {int(width_after)} ({ratios_after[i]:.1f}%)',
                        ha='left', va='center', fontsize=8, fontweight='bold', color='#d68910')

    else:
        ax6.text(0.5, 0.5, 'No rejection reasons data available', ha='center', va='center',
                fontsize=16, transform=ax6.transAxes)
        ax6.axis('off')

    # Save figure
    chart_file = os.path.join(output_path, 'comparison_dashboard.png')
    plt.savefig(chart_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Comparison dashboard saved to: {chart_file}")


if __name__ == "__main__":
    # Example usage
    print("Comparison Dashboard Generator")
    print("This module should be imported and called from other scripts")
    print("\nExample usage:")
    print("  from compare_reports import generate_comparison_dashboard")
    print("  generate_comparison_dashboard(")
    print("      excel_file_before='before.xlsx',")
    print("      excel_file_after='after.xlsx',")
    print("      event_type='MHE01'")
    print("  )")
    generate_comparison_dashboard(
        excel_file_before='/ssd1/thinhnv/LFVN/auto_test_dev/experiments/MHE01_bottom_center_min_y_150_cam_80_166_75_2.7_cam_zone_63_moving/MHE01/Input_LFVN_Event_T10_Event_processed.xlsx',
        excel_file_after='/ssd1/thinhnv/LFVN/auto_test_dev/experiments/MHE01_bottom_center_min_y_150_cam_80_166_75_2.7_cam_zone_63_moving/MHE01/Output_LFVN_Event_T10_Event_processed.xlsx',
        event_type='MHE01',
        output_path='comparison_dashboard'
    )