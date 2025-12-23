import pandas as pd
import os
from pathlib import Path
import re

# Paths
OUTPUT_PIPELINE_DIR = '/ssd1/thinhnv/LFVN/full_pipeline_test/ouptut_full_pipeline'
CSV_FILE = '/ssd1/thinhnv/LFVN/LFVN_06-10_20-10.csv'
OUTPUT_XLSX = '/ssd1/thinhnv/LFVN/full_pipeline_test/report/LFVN_06-10_20-10_Labled_new.xlsx'

print("=" * 80)
print("CREATING LABELED XLSX FILE")
print("=" * 80)

# Step 1: Read the CSV file with event data
print("\n[1] Reading CSV file...")
csv_df = pd.read_csv(CSV_FILE)
print(f"   CSV file loaded: {len(csv_df)} rows")
print(f"   Columns: {csv_df.columns.tolist()}")

# Step 2: Scan the output pipeline folder for all events
print("\n[2] Scanning output pipeline folder for events...")
events_data = []

# Walk through all event types, cameras, and event folders
for event_type in os.listdir(OUTPUT_PIPELINE_DIR):
    event_type_path = os.path.join(OUTPUT_PIPELINE_DIR, event_type)

    if not os.path.isdir(event_type_path):
        continue

    print(f"   Processing event type: {event_type}")

    for camera_name in os.listdir(event_type_path):
        camera_path = os.path.join(event_type_path, camera_name)

        if not os.path.isdir(camera_path):
            continue

        # List all event folders in this camera
        for event_folder in os.listdir(camera_path):
            event_folder_path = os.path.join(camera_path, event_folder)

            if not os.path.isdir(event_folder_path):
                continue

            # Extract event code from folder name
            # Remove "_llava_True" or "_llava_False" suffix if present
            event_code = event_folder
            event_code = re.sub(r'_llava_(True|False)$', '', event_code)

            # Find video files in the event folder
            video_files = [f for f in os.listdir(event_folder_path) if f.endswith('.mp4')]
            video_name = video_files[0] if video_files else ''

            events_data.append({
                'event_code': event_code,
                'event_type': event_type,
                'camera_name': camera_name,
                'folder_name': event_folder,
                'video_name': video_name,
                'folder_path': event_folder_path
            })

print(f"   Found {len(events_data)} events in output pipeline")

# Step 3: Create DataFrame from events data
print("\n[3] Creating events DataFrame...")
events_df = pd.DataFrame(events_data)

# Step 4: Match events with CSV data
print("\n[4] Matching events with CSV data...")
results = []
matched_count = 0
unmatched_count = 0

for idx, event in events_df.iterrows():
    event_code = event['event_code']

    # Find matching row in CSV by event_detected_code
    csv_match = csv_df[csv_df['event_detected_code'] == event_code]

    if len(csv_match) > 0:
        matched_count += 1
        csv_row = csv_match.iloc[0]

        # Determine Provider AI result and Reason
        internal_status = csv_row['internal_status']
        internal_note = csv_row.get('internal_note', '')

        if internal_status == 'APPROVED':
            provider_ai_result = 'Approve'
            reason = ''
        elif internal_status == 'REJECTED':
            provider_ai_result = 'Reject'
            reason = internal_note if pd.notna(internal_note) else 'Unknown rejection reason'
            if "trùng pallet" in reason.lower():
                reason = "Trùng pallet khi khoảng cách event <60p"
        else:
            provider_ai_result = internal_status
            reason = internal_note if pd.notna(internal_note) else ''

        results.append({
            'ID': idx + 1,
            'Camera name': event['camera_name'],
            'Folder name ': event['folder_name'],  # Note: trailing space to match original
            'Video name': event['video_name'],
            'Event Type': event['event_type'],
            'Provider AI resuft': provider_ai_result,  # Note: keeping typo to match original
            'Reason': reason
        })
    else:
        unmatched_count += 1
        # Add unmatched events with empty Provider AI result
        # results.append({
        #     'ID': idx + 1,
        #     'Camera name': event['camera_name'],
        #     'Folder name ': event['folder_name'],
        #     'Video name': event['video_name'],
        #     'Event Type': event['event_type'],
        #     'Provider AI resuft': '',
        #     'Reason': 'Not found in CSV'
        # })

print(f"   Matched events: {matched_count}")
print(f"   Unmatched events: {unmatched_count}")

# Step 5: Create final DataFrame and save to Excel
print("\n[5] Creating final DataFrame and saving to Excel...")
results_df = pd.DataFrame(results)

# Sort by Event Type and Camera name for better organization
results_df = results_df.sort_values(['Event Type', 'Camera name', 'ID'])

# Reset ID to be sequential after sorting
results_df['ID'] = range(1, len(results_df) + 1)

# Save to Excel
results_df.to_excel(OUTPUT_XLSX, index=False, engine='openpyxl')

print(f"   XLSX file saved: {OUTPUT_XLSX}")
print(f"   Total rows: {len(results_df)}")

# Step 6: Print summary statistics
print("\n" + "=" * 80)
print("SUMMARY STATISTICS")
print("=" * 80)
print(f"Total events processed: {len(results_df)}")
print(f"\nBy Event Type:")
for event_type, count in results_df['Event Type'].value_counts().items():
    print(f"  {event_type}: {count}")

if 'Provider AI resuft' in results_df.columns:
    approve_count = (results_df['Provider AI resuft'] == 'Approve').sum()
    reject_count = (results_df['Provider AI resuft'] == 'Reject').sum()
    empty_count = (results_df['Provider AI resuft'] == '').sum()
    print(f"\nBy Provider AI Result:")
    print(f"  Approve: {approve_count}")
    print(f"  Reject: {reject_count}")
    print(f"  Not labeled: {empty_count}")

print("\n" + "=" * 80)
print("COMPLETED SUCCESSFULLY!")
print("=" * 80)
