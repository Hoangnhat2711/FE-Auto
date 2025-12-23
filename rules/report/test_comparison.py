#!/usr/bin/env python3
"""
Test script for comparison dashboard functionality
"""

from compare_reports import generate_comparison_dashboard
import pandas as pd
import shutil

print("=" * 80)
print("TESTING COMPARISON DASHBOARD")
print("=" * 80)

# For testing, we'll use the same file twice (simulating before/after)
# In real usage, you would have two different files
excel_file = '/ssd1/thinhnv/LFVN/full_pipeline_test/ouptut_full_pipeline_final_v2/MHE01/Input_LFVN_06-10_20-10_Labled_new.xlsx'
out_excel_file = '/ssd1/thinhnv/LFVN/full_pipeline_test/ouptut_full_pipeline_final_v2/MHE01/Output_LFVN_06-10_20-10_Labled_new.xlsx'

# Check if file exists
import os
if not os.path.exists(excel_file):
    print(f"ERROR: Test file '{excel_file}' not found!")
    print("Please ensure the Excel file exists in the current directory.")
    exit(1)

# Test 1: Compare all event types
print("\n" + "=" * 80)
print("TEST 1: Compare all event types")
print("=" * 80)
print("Note: Using same file for demonstration (in real use, you'd have 2 different files)")

# output_dir1 = generate_comparison_dashboard(
#     excel_file_before=excel_file,
#     excel_file_after=excel_file,
#     event_type='all',
#     output_path='test_comparison_all'
# )
# print(f"\nComparison dashboard generated in: {output_dir1}")

# Test 2: Compare specific event type (MHE01)
print("\n\n" + "=" * 80)
print("TEST 2: Compare specific event type (MHE01)")
print("=" * 80)

output_dir2 = generate_comparison_dashboard(
    excel_file_before=excel_file,
    excel_file_after=out_excel_file,
    event_type='MHE01',
    output_path='test_comparison_mhe04'
)
print(f"\nComparison dashboard generated in: {output_dir2}")

# Test 3: Create simulated before/after data with improvements
print("\n\n" + "=" * 80)
print("TEST 3: Create simulated data showing improvements")
print("=" * 80)

# Read original data
df = pd.read_excel(excel_file)
df.columns = df.columns.str.strip()

# Create "BEFORE" version - simulate worse performance
df_before = df.copy()
# Randomly change some Approve to Reject to simulate worse performance
import numpy as np
np.random.seed(42)
approve_indices = df_before[df_before['Provider AI resuft'] == 'Approve'].index
downgrade_indices = np.random.choice(approve_indices, size=int(len(approve_indices) * 0.15), replace=False)
df_before.loc[downgrade_indices, 'Provider AI resuft'] = 'Reject'
df_before.loc[downgrade_indices, 'Reason'] = 'Simulated false rejection (before improvement)'

# Create "AFTER" version - use original data (better performance)
df_after = df.copy()

# Save temporary files
temp_before = 'temp_before.xlsx'
temp_after = 'temp_after.xlsx'
df_before.to_excel(temp_before, index=False)
df_after.to_excel(temp_after, index=False)

print(f"Created simulated data:")
print(f"  BEFORE: {len(df_before)} records, {(df_before['Provider AI resuft'] == 'Approve').sum()} approved")
print(f"  AFTER: {len(df_after)} records, {(df_after['Provider AI resuft'] == 'Approve').sum()} approved")
print(f"  Expected improvement: ~15% increase in approval rate")

output_dir3 = generate_comparison_dashboard(
    excel_file_before=temp_before,
    excel_file_after=temp_after,
    event_type='MHE01',
    output_path='test_comparison_simulated'
)
print(f"\nComparison dashboard generated in: {output_dir3}")

# Cleanup temporary files
os.remove(temp_before)
os.remove(temp_after)

print("\n\n" + "=" * 80)
print("ALL COMPARISON TESTS COMPLETED!")
print("=" * 80)
print("\nGenerated dashboards:")
print(f"  1. All events: {output_dir1}/")
print(f"  2. MHE01 only: {output_dir2}/")
print(f"  3. Simulated improvement: {output_dir3}/")
print("\nEach directory contains:")
print("  - comparison_dashboard.png: Visual comparison charts")
print("  - comparison_report.txt: Detailed comparison statistics")
