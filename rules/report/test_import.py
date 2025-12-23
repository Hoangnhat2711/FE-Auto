#!/usr/bin/env python3
"""
Test script to demonstrate importing and using generate_report.py as a module
"""

from generate_report import generate_analysis_reports

# Example 1: Generate all reports with default settings
print("=" * 80)
print("TEST 1: Generate all reports")
print("=" * 80)
output_dir = generate_analysis_reports(
    excel_file_path='LFVN_06-10_20-10_Labled_new.xlsx',
    output_path='test_output_all'
)
print(f"\nReports generated in: {output_dir}")

# Example 2: Generate report for specific event type (MHE01)
print("\n\n" + "=" * 80)
print("TEST 2: Generate report for specific event type (MHE01)")
print("=" * 80)
output_dir2 = generate_analysis_reports(
    excel_file_path='LFVN_06-10_20-10_Labled_new.xlsx',
    output_path='test_output_mhe01',
    event_type='MHE01'
)
print(f"\nReports generated in: {output_dir2}")

# Example 3: Test output path collision handling
print("\n\n" + "=" * 80)
print("TEST 3: Test output path collision (should create test_output_all1)")
print("=" * 80)
output_dir3 = generate_analysis_reports(
    excel_file_path='LFVN_06-10_20-10_Labled_new.xlsx',
    output_path='test_output_all'  # This already exists from TEST 1
)
print(f"\nReports generated in: {output_dir3}")

print("\n\n" + "=" * 80)
print("ALL TESTS COMPLETED SUCCESSFULLY!")
print("=" * 80)
