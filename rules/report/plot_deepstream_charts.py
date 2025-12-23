#!/usr/bin/env python3
import argparse
import os
from glob import glob

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# =========================
# Core plotting function
# =========================
def plot_test1_dashboard(report_dir: str):
    csv_files = sorted(glob(os.path.join(report_dir, "detailed_results_*.csv")))
    if not csv_files:
        raise RuntimeError(f"No detailed_results_*.csv found in {report_dir}")

    # Lấy file mới nhất
    csv_path = csv_files[-1]
    df = pd.read_csv(csv_path)

    required_cols = {"class_name", "ap", "num_gt", "num_pred"}
    if not required_cols.issubset(df.columns):
        raise RuntimeError(
            f"CSV missing required columns. Found: {df.columns}"
        )

    # =========================
    # Global statistics
    # =========================
    avg_map = df["ap"].mean()
    num_classes = df["class_name"].nunique()
    total_gt = int(df["num_gt"].sum())
    total_pred = int(df["num_pred"].sum())

    # Sort classes by AP
    df_sorted = df.sort_values("ap")

    # Prediction / GT ratio
    df_sorted["pred_ratio"] = (
        df_sorted["num_pred"] / df_sorted["num_gt"].replace(0, np.nan) * 100
    )

    # =========================
    # Figure layout
    # =========================
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(
        nrows=4,
        ncols=2,
        height_ratios=[0.6, 1.8, 1.8, 1.4],
        hspace=0.45,
        wspace=0.25
    )

    # =========================
    # Title
    # =========================
    fig.suptitle(
        "TEST 1 – DEEPSTREAM PERFORMANCE DASHBOARD\n"
        f"Report: {os.path.basename(csv_path)}",
        fontsize=18,
        fontweight="bold",
        y=0.98
    )

    # =========================
    # Summary box
    # =========================
    ax_summary = fig.add_subplot(gs[0, :])
    ax_summary.axis("off")

    summary_text = (
        f"Average mAP: {avg_map:.4f}    |    "
        f"Classes: {num_classes}    |    "
        f"Total GT: {total_gt:,}    |    "
        f"Total Predictions: {total_pred:,}"
    )

    ax_summary.text(
        0.5,
        0.5,
        summary_text,
        ha="center",
        va="center",
        fontsize=13,
        bbox=dict(boxstyle="round,pad=0.5", fc="#F5F5F5", ec="#999999"),
    )

    # =========================
    # mAP per class (sorted)
    # =========================
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.barh(
        df_sorted["class_name"],
        df_sorted["ap"],
        color="#4CAF50",
        alpha=0.85
    )
    ax1.axvline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.6)
    ax1.set_title("mAP per Class (Sorted)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Average Precision")
    ax1.set_xlim(0, 1.0)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    # =========================
    # GT vs Prediction ratio
    # =========================
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.barh(
        df_sorted["class_name"],
        df_sorted["pred_ratio"],
        color="#FF9800",
        alpha=0.85
    )
    ax2.axvline(100, color="red", linestyle="--", linewidth=1, alpha=0.6)
    ax2.set_title("Prediction / GT Ratio (%)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Prediction Ratio (%)")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    # =========================
    # mAP quality distribution
    # =========================
    ax3 = fig.add_subplot(gs[2, :])

    bins = [0.0, 0.3, 0.5, 0.7, 1.0]
    labels = [
        "Poor (<0.3)",
        "Low (0.3–0.5)",
        "Good (0.5–0.7)",
        "Excellent (>0.7)",
    ]

    df["quality"] = pd.cut(df["ap"], bins=bins, labels=labels)
    quality_counts = df["quality"].value_counts().sort_index()

    colors = ["#F44336", "#FF9800", "#FFC107", "#4CAF50"]

    ax3.bar(
        quality_counts.index,
        quality_counts.values,
        color=colors,
        alpha=0.9
    )

    ax3.set_title("mAP Quality Distribution", fontsize=13, fontweight="bold")
    ax3.set_ylabel("Number of Classes")
    ax3.grid(axis="y", linestyle="--", alpha=0.4)

    # Annotate counts
    for i, v in enumerate(quality_counts.values):
        ax3.text(i, v + 0.05, str(v), ha="center", fontsize=11)

    # =========================
    # Insight box
    # =========================
    ax4 = fig.add_subplot(gs[3, :])
    ax4.axis("off")

    weak = (df["ap"] < 0.3).sum()
    medium = ((df["ap"] >= 0.3) & (df["ap"] < 0.5)).sum()
    strong = (df["ap"] >= 0.7).sum()

    insight_text = (
        f"Insight:\n"
        f"• Weak classes (mAP < 0.3): {weak}\n"
        f"• Medium classes (0.3–0.5): {medium}\n"
        f"• Strong classes (mAP ≥ 0.7): {strong}\n"
        f"→ Recommendation: Focus on weak & medium classes for next model iteration."
    )

    ax4.text(
        0.01,
        0.9,
        insight_text,
        ha="left",
        va="top",
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.6", fc="#FAFAFA", ec="#BBBBBB"),
    )

    # =========================
    # Save output
    # =========================
    out_dir = os.path.join(report_dir, "charts")
    os.makedirs(out_dir, exist_ok=True)

    out_path = os.path.join(out_dir, "test1_deepstream_dashboard.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"✅ Test1 dashboard saved to: {out_path}")


# =========================
# CLI
# =========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report_dir",
        required=True,
        help="Path to deepstream_reports directory"
    )
    args = parser.parse_args()

    plot_test1_dashboard(args.report_dir)
