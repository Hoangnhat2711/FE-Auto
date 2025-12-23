import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
import numpy as np

# Use a non-interactive backend for matplotlib
matplotlib.use('Agg')

# Set style for better-looking charts
plt.style.use('seaborn-v0_8-darkgrid')

# Event type mapping for display names
MAP_EVENT_TYPE = {
    "MHE01": "MHE01-COLLISION",
    "HM05": "HM05-NWALKWAY",
    "HM07": "HM07-SIT2M",
    "MHE03": "MHE03-MCROSSR",
    "MHE04": "MHE04-MOV8PALLETS",
    "MHE10": "MHE10-LOADHIGH",
    "PL03": "PL03-PALLETWRONG",
}

class LabelModelComparison:
    def __init__(self, label_file, model_file):
        print("Loading data...")
        self.label_df = pd.read_excel(label_file)
        self.model_df = pd.read_excel(model_file)
        self._prepare_data()

    def _prepare_data(self):
        """Normalize column names and prepare data"""
        # Standardize column names
        self.label_df.columns = [col.strip() for col in self.label_df.columns]
        self.model_df.columns = [col.strip() for col in self.model_df.columns]

        # Map to standard column names
        # Label file: Camera name, Video name, Event Type, Provider AI result
        # Model file: Camera name, Video name, Event Type (being in file = predicted event)

        self.label_df = self.label_df.rename(columns={
            'Camera name': 'camera',
            'Video name': 'video',
            'Event Type': 'rule',
            'Provider AI result': 'status'
        })

        # Keep Reason column if it exists
        if 'Reason' not in self.label_df.columns:
            self.label_df['Reason'] = 'Unknown'

        self.model_df = self.model_df.rename(columns={
            'Camera name': 'camera',
            'Video name': 'video',
            'Event Type': 'rule'
        })

        # Normalize video names (remove .mp4 extension if present)
        self.label_df['video'] = self.label_df['video'].astype(str).str.replace('.mp4', '', regex=False)
        self.model_df['video'] = self.model_df['video'].astype(str).str.replace('.mp4', '', regex=False)

        # Label file: Approve = has event, Reject = no event
        self.label_df['has_event'] = self.label_df['status'].astype(str).str.lower().str.contains('approve')

        # Model file: If video appears in prediction file = model predicts event
        # We'll mark all videos in model file as predicted to have event
        self.model_df['predicted_event'] = True

    def get_label_statistics(self, rule_filter=None):
        """Generate statistics for label data"""
        df = self.label_df.copy()
        if rule_filter:
            df = df[df['rule'] == rule_filter]

        stats = {
            'total_videos': len(df),
            'total_events': df['has_event'].sum(),
            'total_non_events': (~df['has_event']).sum(),
            'event_ratio': df['has_event'].mean(),
            'by_rule': df.groupby('rule').agg({
                'has_event': ['sum', 'count', 'mean']
            }).round(3),
            'by_camera': df.groupby('camera').agg({
                'has_event': ['sum', 'count', 'mean']
            }).round(3),
            'by_rule_camera': df.groupby(['rule', 'camera']).agg({
                'has_event': ['sum', 'count', 'mean']
            }).round(3)
        }
        return stats

    def compare_label_model(self, rule_filter=None):
        """Compare label and model predictions"""
        # Left merge: keep all labels, match with predictions where available
        # If video not in model_df, it means model predicted no event
        merged = pd.merge(
            self.label_df,
            self.model_df[['video', 'camera', 'rule', 'predicted_event']],
            on=['video', 'camera', 'rule'],
            how='left'
        )

        # Fill NaN in predicted_event with False (not in prediction file = no event predicted)
        merged['predicted_event'] = merged['predicted_event'].fillna(False).astype(bool)

        if rule_filter:
            merged = merged[merged['rule'] == rule_filter]

        # Calculate confusion matrix metrics
        # TP: Label says event (Approve) AND Model predicts event (in file)
        tp = ((merged['has_event']) & (merged['predicted_event'])).sum()

        # TN: Label says no event (Reject) AND Model predicts no event (not in file)
        tn = ((~merged['has_event']) & (~merged['predicted_event'])).sum()

        # FP: Label says no event (Reject) BUT Model predicts event (in file)
        fp = ((~merged['has_event']) & (merged['predicted_event'])).sum()

        # FN: Label says event (Approve) BUT Model predicts no event (not in file)
        fn = ((merged['has_event']) & (~merged['predicted_event'])).sum()

        total = len(merged)
        accuracy = (tp + tn) / total if total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        comparison = {
            'total_samples': total,
            'true_positive': int(tp),
            'true_negative': int(tn),
            'false_positive': int(fp),
            'false_negative': int(fn),
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'by_rule': merged.groupby('rule', group_keys=False).apply(
                lambda x: pd.Series({
                    'tp': ((x['has_event']) & (x['predicted_event'])).sum(),
                    'tn': ((~x['has_event']) & (~x['predicted_event'])).sum(),
                    'fp': ((~x['has_event']) & (x['predicted_event'])).sum(),
                    'fn': ((x['has_event']) & (~x['predicted_event'])).sum(),
                    'accuracy': ((x['has_event'] == x['predicted_event']).sum() / len(x))
                }), include_groups=False
            ),
            'by_camera': merged.groupby('camera', group_keys=False).apply(
                lambda x: pd.Series({
                    'tp': ((x['has_event']) & (x['predicted_event'])).sum(),
                    'tn': ((~x['has_event']) & (~x['predicted_event'])).sum(),
                    'fp': ((~x['has_event']) & (x['predicted_event'])).sum(),
                    'fn': ((x['has_event']) & (~x['predicted_event'])).sum(),
                    'accuracy': ((x['has_event'] == x['predicted_event']).sum() / len(x))
                }), include_groups=False
            )
        }

        return comparison, merged

    def plot_label_statistics(self, rule_filter=None, save_path='label_stats.png'):
        """Plot label statistics"""
        print(f"Generating label statistics plots...")
        df = self.label_df.copy()
        if rule_filter:
            df = df[df['rule'] == rule_filter]

        # Calculate statistics
        total_videos = len(df)
        total_events = df['has_event'].sum()
        total_non_events = (~df['has_event']).sum()

        # Get all unique rules
        all_rules = sorted([r for r in df['rule'].unique() if pd.notna(r)])
        num_rules = len(all_rules)

        # Calculate figure height - add section for combined rule distribution
        bottom_height = 8  # Fixed height for combined distribution chart
        total_height = 16 + bottom_height

        # Create figure with GridSpec
        fig = plt.figure(figsize=(24, total_height))
        report_name = f"Label Statistics - {rule_filter}" if rule_filter else "Label Statistics - All Rules"
        fig.suptitle(report_name, fontsize=20, fontweight='bold', y=0.998)

        # Create main grid: top section for summary, bottom for combined rule distribution
        gs_main = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[16, bottom_height], hspace=0.3)

        # Top section: 3x3 grid for summary charts
        gs = gridspec.GridSpecFromSubplotSpec(3, 3, subplot_spec=gs_main[0], hspace=0.4, wspace=0.3)

        # Chart 1: Total Videos
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.text(0.5, 0.5, f'{total_videos}', ha='center', va='center',
                 fontsize=60, fontweight='bold', color='#2E86AB')
        ax1.text(0.5, 0.15, 'Total Videos', ha='center', va='center',
                 fontsize=16, fontweight='bold')
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.axis('off')
        ax1.set_facecolor('#E8F4F8')

        # Chart 2: Event vs Non-Event Pie Chart
        ax2 = fig.add_subplot(gs[0, 1])
        if total_events > 0 or total_non_events > 0:
            colors = ['#06D6A0', '#EF476F']
            wedges, texts, autotexts = ax2.pie([total_events, total_non_events],
                                                 labels=['Has Event', 'No Event'],
                                                 autopct='%1.1f%%',
                                                 colors=colors,
                                                 startangle=90,
                                                 textprops={'fontsize': 12, 'fontweight': 'bold'})
            ax2.set_title('Event vs Non-Event Distribution', fontsize=14, fontweight='bold', pad=20)

        # Chart 3: Event vs Non-Event Bar Chart
        ax3 = fig.add_subplot(gs[0, 2])
        colors = ['#06D6A0', '#EF476F']
        bars = ax3.bar(['Has Event', 'No Event'], [total_events, total_non_events], color=colors, alpha=0.8)
        ax3.set_ylabel('Number of Videos', fontsize=12, fontweight='bold')
        ax3.set_title('Event Count', fontsize=14, fontweight='bold', pad=20)
        ax3.grid(axis='y', alpha=0.3)
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                     f'{int(height)}',
                     ha='center', va='bottom', fontsize=12, fontweight='bold')

        # Chart 4: Events by Rule (horizontal bars)
        ax4 = fig.add_subplot(gs[1, 0])
        rule_event_counts = df[df['has_event']].groupby('rule').size().sort_values(ascending=True)
        if len(rule_event_counts) > 0:
            bars = ax4.barh(range(len(rule_event_counts)), rule_event_counts.values,
                           color='#118AB2', alpha=0.8, height=0.7)
            ax4.set_yticks(range(len(rule_event_counts)))
            ax4.set_yticklabels(rule_event_counts.index, fontsize=11)
            ax4.set_xlabel('Number of Videos with Events', fontsize=13, fontweight='bold')
            ax4.set_ylabel('Rule', fontsize=13, fontweight='bold')
            ax4.set_title('Videos with Events by Rule', fontsize=15, fontweight='bold', pad=20)
            ax4.grid(axis='x', alpha=0.3)
            for i, bar in enumerate(bars):
                width = bar.get_width()
                ax4.text(width, bar.get_y() + bar.get_height()/2.,
                         f' {int(width)}',
                         ha='left', va='center', fontsize=11, fontweight='bold')

        # Chart 5: Event Ratio by Rule
        ax5 = fig.add_subplot(gs[1, 1])
        rule_ratio = df.groupby('rule')['has_event'].mean().sort_values(ascending=True)
        if len(rule_ratio) > 0:
            colors_ratio = ['#06D6A0' if val >= 0.5 else '#FFD166' if val >= 0.3 else '#EF476F'
                           for val in rule_ratio.values]
            bars = ax5.barh(range(len(rule_ratio)), rule_ratio.values * 100,
                           color=colors_ratio, alpha=0.8, height=0.7)
            ax5.set_yticks(range(len(rule_ratio)))
            ax5.set_yticklabels(rule_ratio.index, fontsize=11)
            ax5.set_xlabel('Event Ratio (%)', fontsize=13, fontweight='bold')
            ax5.set_ylabel('Rule', fontsize=13, fontweight='bold')
            ax5.set_title('Event Ratio by Rule', fontsize=15, fontweight='bold', pad=20)
            ax5.set_xlim(0, 100)
            ax5.grid(axis='x', alpha=0.3)
            for i, bar in enumerate(bars):
                width = bar.get_width()
                ax5.text(width + 2, bar.get_y() + bar.get_height()/2.,
                         f'{width:.1f}%',
                         ha='left', va='center', fontsize=11, fontweight='bold')

        # Chart 6: Total videos by Rule
        ax6 = fig.add_subplot(gs[1, 2])
        rule_total_counts = df.groupby('rule').size().sort_values(ascending=False)
        if len(rule_total_counts) > 0:
            event_colors = plt.cm.Set3(np.linspace(0, 1, len(rule_total_counts)))
            bars = ax6.bar(range(len(rule_total_counts)), rule_total_counts.values,
                           color=event_colors, alpha=0.8)
            ax6.set_xticks(range(len(rule_total_counts)))
            ax6.set_xticklabels(rule_total_counts.index, rotation=45, ha='right', fontsize=10)
            ax6.set_ylabel('Number of Videos', fontsize=12, fontweight='bold')
            ax6.set_title('Total Videos by Rule', fontsize=14, fontweight='bold', pad=20)
            ax6.grid(axis='y', alpha=0.3)
            for bar in bars:
                height = bar.get_height()
                ax6.text(bar.get_x() + bar.get_width()/2., height,
                         f'{int(height)}',
                         ha='center', va='bottom', fontsize=9, fontweight='bold')

        # Chart 7: Events by Camera (horizontal bars, top cameras)
        ax7 = fig.add_subplot(gs[2, :2])
        camera_event_counts = df[df['has_event']].groupby('camera').size().sort_values(ascending=False).head(20)
        if len(camera_event_counts) > 0:
            camera_names_short = [name.replace('linfox_DCBD-', '').replace('linfox_DCBN-', '').replace('_', ' ')
                                 for name in camera_event_counts.index]
            bars = ax7.barh(range(len(camera_names_short)), camera_event_counts.values,
                           color='#118AB2', alpha=0.8, height=0.7)
            ax7.set_yticks(range(len(camera_names_short)))
            ax7.set_yticklabels(camera_names_short, fontsize=10)
            ax7.set_xlabel('Number of Videos with Events', fontsize=13, fontweight='bold')
            ax7.set_ylabel('Camera', fontsize=13, fontweight='bold')
            ax7.set_title('Videos with Events by Camera (Top 20)', fontsize=15, fontweight='bold', pad=20)
            ax7.grid(axis='x', alpha=0.3)
            ax7.invert_yaxis()
            for i, bar in enumerate(bars):
                width = bar.get_width()
                ax7.text(width, bar.get_y() + bar.get_height()/2.,
                         f' {int(width)}',
                         ha='left', va='center', fontsize=10, fontweight='bold')

        # Chart 8: Rule Distribution Heatmap - Camera vs Rule (top cameras)
        ax8 = fig.add_subplot(gs[2, 2])
        top_cameras = df.groupby('camera').size().sort_values(ascending=False).head(10).index
        df_top_cameras = df[df['camera'].isin(top_cameras)]

        # Calculate percentage of each rule per camera
        if len(df_top_cameras) > 0:
            # Create pivot: for each camera, count videos per rule
            camera_rule_counts = df_top_cameras.groupby(['camera', 'rule']).size().unstack(fill_value=0)
            # Convert to percentages (each camera row sums to 100%)
            camera_rule_pct = camera_rule_counts.div(camera_rule_counts.sum(axis=1), axis=0) * 100

            if not camera_rule_pct.empty:
                sns.heatmap(camera_rule_pct, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax8,
                           cbar_kws={'label': 'Rule Distribution (%)'}, vmin=0, vmax=100)
                ax8.set_title('Rule Distribution per Camera (Top 10)\n(Each row shows % of videos per rule)',
                             fontsize=13, fontweight='bold', pad=20)
                ax8.set_xlabel('Rule', fontsize=12, fontweight='bold')
                ax8.set_ylabel('Camera', fontsize=12, fontweight='bold')
                # Shorten camera names on y-axis
                camera_labels = [label.get_text().replace('linfox_DCBD-', '').replace('linfox_DCBN-', '')
                               for label in ax8.get_yticklabels()]
                ax8.set_yticklabels(camera_labels, rotation=0, fontsize=9)

        # ============= COMBINED RULE DISTRIBUTION CHART =============
        # Bottom section: Single chart showing all rules' event vs no-event distributions
        ax_combined = fig.add_subplot(gs_main[1])

        # Prepare data for all rules
        rule_data = []
        for rule in all_rules:
            rule_df = df[df['rule'] == rule]
            rule_events = rule_df['has_event'].sum()
            rule_no_events = (~rule_df['has_event']).sum()
            rule_total = len(rule_df)

            # Map rule name
            rule_display_name = MAP_EVENT_TYPE.get(rule, rule)

            rule_data.append({
                'rule': rule_display_name,
                'has_event': rule_events,
                'no_event': rule_no_events,
                'total': rule_total,
                'event_ratio': (rule_events / rule_total * 100) if rule_total > 0 else 0,
                'no_event_ratio': (rule_no_events / rule_total * 100) if rule_total > 0 else 0
            })

        # Create grouped bar chart
        x = np.arange(len(rule_data))
        width = 0.35

        has_event_counts = [r['has_event'] for r in rule_data]
        no_event_counts = [r['no_event'] for r in rule_data]
        rule_names = [r['rule'] for r in rule_data]
        event_ratios = [r['event_ratio'] for r in rule_data]
        no_event_ratios = [r['no_event_ratio'] for r in rule_data]

        bars1 = ax_combined.bar(x - width/2, has_event_counts, width,
                               label='Has Event', color='#06D6A0', alpha=0.9)
        bars2 = ax_combined.bar(x + width/2, no_event_counts, width,
                               label='No Event', color='#EF476F', alpha=0.9)

        # Customize the chart
        ax_combined.set_xlabel('Rule / Event Type', fontsize=14, fontweight='bold', labelpad=10)
        ax_combined.set_ylabel('Number of Videos', fontsize=14, fontweight='bold', labelpad=10)
        ax_combined.set_title('Event vs No-Event Distribution by Rule', fontsize=16, fontweight='bold', pad=20)
        ax_combined.set_xticks(x)
        ax_combined.set_xticklabels(rule_names, rotation=45, ha='right', fontsize=11)
        ax_combined.legend(fontsize=12, loc='upper right')
        ax_combined.grid(axis='y', alpha=0.3)

        # Add value labels on bars (count + percentage)
        for i, bar in enumerate(bars1):
            height = bar.get_height()
            if height > 0:
                ax_combined.text(bar.get_x() + bar.get_width()/2., height,
                               f'{int(height)}\n({event_ratios[i]:.1f}%)',
                               ha='center', va='bottom', fontsize=9, fontweight='bold')

        for i, bar in enumerate(bars2):
            height = bar.get_height()
            if height > 0:
                ax_combined.text(bar.get_x() + bar.get_width()/2., height,
                               f'{int(height)}\n({no_event_ratios[i]:.1f}%)',
                               ha='center', va='bottom', fontsize=9, fontweight='bold')

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")
        plt.close()

    def plot_comparison(self, rule_filter=None, save_path='comparison.png'):
        """Plot comparison between label and model"""
        print(f"Generating comparison plots...")
        comparison, merged = self.compare_label_model(rule_filter)

        # Create figure with GridSpec
        fig = plt.figure(figsize=(24, 26))

        # Map rule filter name if specified
        if rule_filter:
            display_name = MAP_EVENT_TYPE.get(rule_filter, rule_filter)
            report_name = f"Label vs Model Comparison - {display_name}"
        else:
            report_name = "Label vs Model Comparison - All Rules"

        fig.suptitle(f'{report_name}\nInput (Label) vs Predict (Model Output)',
                     fontsize=22, fontweight='bold', y=0.995)

        # Create GridSpec layout - 4 rows to accommodate all charts including rejection reasons
        gs = gridspec.GridSpec(4, 4, figure=fig, hspace=0.45, wspace=0.35,
                              height_ratios=[1, 1, 2.5, 2])

        # Get label and model statistics
        label_total = len(merged)
        label_events = merged['has_event'].sum()
        label_no_events = (~merged['has_event']).sum()

        model_events = merged['predicted_event'].sum()
        model_no_events = (~merged['predicted_event']).sum()

        # Chart 1: Overall Accuracy
        ax1 = fig.add_subplot(gs[0, 0])
        accuracy_pct = comparison['accuracy'] * 100
        bars = ax1.bar(['Accuracy'], [accuracy_pct], color='#2ecc71', alpha=0.8, width=0.5)
        ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax1.set_title('Overall Accuracy', fontsize=14, fontweight='bold', pad=15)
        ax1.set_ylim(0, 100)
        ax1.grid(axis='y', alpha=0.3)
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                     f'{height:.1f}%', ha='center', va='bottom', fontsize=14, fontweight='bold')

        # Chart 2: Precision
        ax2 = fig.add_subplot(gs[0, 1])
        precision_pct = comparison['precision'] * 100
        bars = ax2.bar(['Precision'], [precision_pct], color='#3498db', alpha=0.8, width=0.5)
        ax2.set_ylabel('Precision (%)', fontsize=12, fontweight='bold')
        ax2.set_title('Precision', fontsize=14, fontweight='bold', pad=15)
        ax2.set_ylim(0, 100)
        ax2.grid(axis='y', alpha=0.3)
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                     f'{height:.1f}%', ha='center', va='bottom', fontsize=14, fontweight='bold')

        # Chart 3: Recall
        ax3 = fig.add_subplot(gs[0, 2])
        recall_pct = comparison['recall'] * 100
        bars = ax3.bar(['Recall'], [recall_pct], color='#9b59b6', alpha=0.8, width=0.5)
        ax3.set_ylabel('Recall (%)', fontsize=12, fontweight='bold')
        ax3.set_title('Recall (Sensitivity)', fontsize=14, fontweight='bold', pad=15)
        ax3.set_ylim(0, 100)
        ax3.grid(axis='y', alpha=0.3)
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                     f'{height:.1f}%', ha='center', va='bottom', fontsize=14, fontweight='bold')

        # Chart 4: F1-Score
        ax4 = fig.add_subplot(gs[0, 3])
        f1_pct = comparison['f1_score'] * 100
        bars = ax4.bar(['F1-Score'], [f1_pct], color='#e67e22', alpha=0.8, width=0.5)
        ax4.set_ylabel('F1-Score (%)', fontsize=12, fontweight='bold')
        ax4.set_title('F1-Score', fontsize=14, fontweight='bold', pad=15)
        ax4.set_ylim(0, 100)
        ax4.grid(axis='y', alpha=0.3)
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                     f'{height:.1f}%', ha='center', va='bottom', fontsize=14, fontweight='bold')

        # Chart 5: Label vs Predict Event Distribution
        ax5 = fig.add_subplot(gs[1, 0:2])
        x = np.arange(2)
        width = 0.35

        bars1 = ax5.bar(x - width/2, [label_events, model_events], width,
                       label='Has Event', color='#2ecc71', alpha=0.8)
        bars2 = ax5.bar(x + width/2, [label_no_events, model_no_events], width,
                       label='No Event', color='#e74c3c', alpha=0.8)

        ax5.set_ylabel('Number of Videos', fontsize=13, fontweight='bold')
        ax5.set_title('Label vs Model Prediction Distribution', fontsize=15, fontweight='bold', pad=20)
        ax5.set_xticks(x)
        ax5.set_xticklabels(['Input (Label)', 'Predict (Model)'], fontsize=12, fontweight='bold')
        ax5.legend(fontsize=12, loc='upper right')
        ax5.grid(axis='y', alpha=0.3)

        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax5.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}', ha='center', va='bottom', fontsize=11, fontweight='bold')

        # Chart 6: Confusion Matrix Breakdown
        ax6 = fig.add_subplot(gs[1, 2:])
        conf_categories = ['True Positive\n(Correct)', 'True Negative\n(Correct)',
                          'False Positive\n(Error)', 'False Negative\n(Error)']
        conf_values = [comparison['true_positive'], comparison['true_negative'],
                      comparison['false_positive'], comparison['false_negative']]
        conf_colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']

        bars = ax6.bar(range(len(conf_categories)), conf_values, color=conf_colors, alpha=0.8)
        ax6.set_ylabel('Number of Videos', fontsize=13, fontweight='bold')
        ax6.set_title('Prediction Results Breakdown', fontsize=15, fontweight='bold', pad=20)
        ax6.set_xticks(range(len(conf_categories)))
        ax6.set_xticklabels(conf_categories, fontsize=11, fontweight='bold')
        ax6.grid(axis='y', alpha=0.3)

        # Add value labels with percentages
        for i, bar in enumerate(bars):
            height = bar.get_height()
            percentage = (conf_values[i] / label_total * 100) if label_total > 0 else 0
            ax6.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}\n({percentage:.1f}%)',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

        # Chart 7: Accuracy by Rule (if multiple rules)
        ax7 = fig.add_subplot(gs[2, :2])
        if len(comparison['by_rule']) > 0 and len(comparison['by_rule']) > 1:
            # Map rule names
            rule_acc = (comparison['by_rule']['accuracy'] * 100).sort_values(ascending=True)
            rule_display_names = [MAP_EVENT_TYPE.get(r, r) for r in rule_acc.index]

            colors_rule = ['#2ecc71' if val >= 90 else '#3498db' if val >= 80 else '#f39c12' if val >= 70 else '#e74c3c'
                          for val in rule_acc.values]
            bars = ax7.barh(range(len(rule_display_names)), rule_acc.values,
                           color=colors_rule, alpha=0.8, height=0.6)
            ax7.set_yticks(range(len(rule_display_names)))
            ax7.set_yticklabels(rule_display_names, fontsize=11)
            ax7.set_xlabel('Accuracy (%)', fontsize=13, fontweight='bold')
            ax7.set_ylabel('Rule / Event Type', fontsize=13, fontweight='bold')
            ax7.set_title('Model Accuracy by Rule', fontsize=15, fontweight='bold', pad=20)
            ax7.set_xlim([0, 100])
            ax7.grid(axis='x', alpha=0.3)
            for i, bar in enumerate(bars):
                width = bar.get_width()
                ax7.text(width + 2, bar.get_y() + bar.get_height()/2.,
                         f'{width:.1f}%',
                         ha='left', va='center', fontsize=10, fontweight='bold')
        else:
            ax7.text(0.5, 0.5, 'Single rule analysis', ha='center', va='center',
                    fontsize=14, transform=ax7.transAxes)
            ax7.axis('off')

        # Chart 8: Accuracy by Camera (top 10)
        ax8 = fig.add_subplot(gs[2, 2:])
        if len(comparison['by_camera']) > 0:
            # Get top 10 cameras by number of samples
            camera_sample_counts = merged.groupby('camera').size()
            top_cameras = camera_sample_counts.nlargest(10).index

            # Calculate accuracy for top cameras
            camera_acc_data = []
            for camera in top_cameras:
                camera_merged = merged[merged['camera'] == camera]
                correct = ((camera_merged['has_event'] == camera_merged['predicted_event']).sum())
                total = len(camera_merged)
                acc = (correct / total * 100) if total > 0 else 0
                camera_acc_data.append((camera, acc, total))

            # Sort by accuracy
            camera_acc_data.sort(key=lambda x: x[1])

            camera_names_short = [name[0].replace('linfox_DCBD-', '').replace('linfox_DCBN-', '').replace('_', ' ')
                                 for name in camera_acc_data]
            camera_accs = [acc for _, acc, _ in camera_acc_data]
            camera_counts = [cnt for _, _, cnt in camera_acc_data]

            colors_camera = ['#2ecc71' if val >= 90 else '#3498db' if val >= 80 else '#f39c12' if val >= 70 else '#e74c3c'
                            for val in camera_accs]
            bars = ax8.barh(range(len(camera_names_short)), camera_accs,
                           color=colors_camera, alpha=0.8, height=0.6)
            ax8.set_yticks(range(len(camera_names_short)))
            ax8.set_yticklabels(camera_names_short, fontsize=9)
            ax8.set_xlabel('Accuracy (%)', fontsize=13, fontweight='bold')
            ax8.set_ylabel('Camera', fontsize=13, fontweight='bold')
            ax8.set_title('Model Accuracy by Camera (Top 10)', fontsize=15, fontweight='bold', pad=20)
            ax8.set_xlim([0, 100])
            ax8.grid(axis='x', alpha=0.3)
            for i, bar in enumerate(bars):
                width = bar.get_width()
                ax8.text(width + 2, bar.get_y() + bar.get_height()/2.,
                         f'{width:.0f}% (n={camera_counts[i]})',
                         ha='left', va='center', fontsize=8, fontweight='bold')

        # Chart 9: Rejection Reasons from Label File
        ax9 = fig.add_subplot(gs[3, :])

        # Get rejection reasons from label file for this rule
        if rule_filter:
            rejected_df = self.label_df[(self.label_df['rule'] == rule_filter) &
                                       (~self.label_df['has_event'])]
        else:
            rejected_df = self.label_df[~self.label_df['has_event']]

        if len(rejected_df) > 0 and 'Reason' in rejected_df.columns:
            # Get rejection reasons
            reason_counts = rejected_df['Reason'].value_counts().head(15)

            if len(reason_counts) > 0:
                # Calculate percentages
                total_rejects = len(rejected_df)
                reason_ratios = (reason_counts / total_rejects * 100)

                # Shorten reason names for display
                reason_labels = []
                for reason in reason_counts.index:
                    reason_str = str(reason)
                    if len(reason_str) > 50:
                        reason_labels.append(reason_str[:47] + '...')
                    else:
                        reason_labels.append(reason_str)

                # Create horizontal bar chart
                colors_reasons = plt.cm.Reds(np.linspace(0.4, 0.8, len(reason_counts)))
                bars = ax9.barh(range(len(reason_labels)), reason_counts.values,
                               color=colors_reasons, alpha=0.8, height=0.7)

                ax9.set_yticks(range(len(reason_labels)))
                ax9.set_yticklabels(reason_labels, fontsize=10)
                ax9.set_xlabel('Number of Rejected Videos', fontsize=13, fontweight='bold')
                ax9.set_ylabel('Rejection Reason', fontsize=13, fontweight='bold')
                ax9.set_title(f'Top 15 Rejection Reasons in Label File ({total_rejects} total rejected)',
                             fontsize=15, fontweight='bold', pad=20)
                ax9.grid(axis='x', alpha=0.3)
                ax9.invert_yaxis()

                # Add value labels with count and percentage
                for i, bar in enumerate(bars):
                    width = bar.get_width()
                    if width > 0:
                        ax9.text(width, bar.get_y() + bar.get_height()/2.,
                                f' {int(width)} ({reason_ratios.iloc[i]:.1f}%)',
                                ha='left', va='center', fontsize=9, fontweight='bold')
            else:
                ax9.text(0.5, 0.5, 'No rejection reasons available', ha='center', va='center',
                        fontsize=14, transform=ax9.transAxes)
                ax9.axis('off')
        else:
            ax9.text(0.5, 0.5, 'No rejected videos for this rule', ha='center', va='center',
                    fontsize=14, transform=ax9.transAxes)
            ax9.axis('off')

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")
        plt.close()

    def generate_report(self, rule_filter=None, output_dir='./reports'):
        """Generate complete report"""
        Path(output_dir).mkdir(exist_ok=True)

        # Generate label statistics (overall)
        print(f"\n{'='*60}")
        print(f"LABEL STATISTICS (All Rules)")
        print(f"{'='*60}")
        stats = self.get_label_statistics(None)
        print(f"Total Videos: {stats['total_videos']}")
        print(f"Videos with Events: {stats['total_events']} ({stats['event_ratio']:.1%})")
        print(f"Videos without Events: {stats['total_non_events']} ({(1-stats['event_ratio']):.1%})")

        print(f"\nBy Rule:")
        print(stats['by_rule'].to_string())

        # Generate label statistics plot (overall)
        self.plot_label_statistics(None, save_path=f"{output_dir}/label_stats_all.png")

        # Get all rules from label data
        all_rules = sorted([r for r in self.label_df['rule'].unique() if pd.notna(r)])

        # Generate comparison for each rule
        print(f"\n{'='*60}")
        print(f"GENERATING COMPARISON REPORTS FOR EACH RULE")
        print(f"{'='*60}")

        for rule in all_rules:
            print(f"\n{'-'*60}")
            print(f"Rule: {rule}")
            print(f"{'-'*60}")

            comparison, merged = self.compare_label_model(rule)

            if comparison['total_samples'] == 0:
                print(f"No data for rule {rule}, skipping...")
                continue

            print(f"Total Samples:   {comparison['total_samples']}")
            print(f"Accuracy:        {comparison['accuracy']:.3f} ({comparison['accuracy']*100:.1f}%)")
            print(f"Precision:       {comparison['precision']:.3f} ({comparison['precision']*100:.1f}%)")
            print(f"Recall:          {comparison['recall']:.3f} ({comparison['recall']*100:.1f}%)")
            print(f"F1-Score:        {comparison['f1_score']:.3f} ({comparison['f1_score']*100:.1f}%)")
            print(f"Confusion Matrix:")
            print(f"  True Positive:  {comparison['true_positive']:4d}")
            print(f"  True Negative:  {comparison['true_negative']:4d}")
            print(f"  False Positive: {comparison['false_positive']:4d}")
            print(f"  False Negative: {comparison['false_negative']:4d}")

            # Generate comparison plot for this rule
            self.plot_comparison(rule, save_path=f"{output_dir}/comparison_{rule}.png")

        print(f"\n{'='*60}")
        print(f"ALL REPORTS COMPLETED!")
        print(f"{'='*60}")


if __name__ == "__main__":
    # Example usage
    label_file = "/ssd1/thinhnv/LFVN/full_pipeline_test/ouptut_full_pipeline_final_full_MHE01_config_layout_min_2/MHE01/Input_LFVN_Event_T10_Event_processed.xlsx"
    model_file = "/ssd1/thinhnv/LFVN/full_pipeline_test/ouptut_full_pipeline_final_full_MHE01_config_layout_min_2/MHE01/Output_LFVN_Event_T10_Event_processed.xlsx"

    # Initialize comparison
    comparer = LabelModelComparison(label_file, model_file)

    # Get available rules
    available_rules = [r for r in comparer.label_df['rule'].unique() if pd.notna(r)]
    print(f"Available rules: {available_rules}")

    # Generate report for all rules
    comparer.generate_report(output_dir='./reports')

    # Generate report for specific rule (optional)
    # Example: Generate report only for MHE01
    # comparer.generate_report(rule_filter='MHE01', output_dir='./reports')
