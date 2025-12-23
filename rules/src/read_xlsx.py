import pandas as pd

def read_excel_to_dict_by_folder(file_path):
    # Đọc file Excel
    df = pd.read_excel(file_path, dtype=str)  # Đọc tất cả cột dưới dạng string để tránh lỗi kiểu dữ liệu

    # Chuyển DataFrame thành danh sách dict
    records = df.to_dict(orient='records')

    # Tạo dict nhóm theo 'Folder name'
    folder_dict = {}
    for record in records:
        folder_name = record.get('Event Type', '').strip()
        if folder_name not in folder_dict:
            folder_dict[folder_name] = []
        folder_dict[folder_name].append(record)

    return folder_dict

# --- VÍ DỤ SỬ DỤNG ---
if __name__ == "__main__":
    file_path = "/ssd1/thinhnv/LFVN/full_pipeline_test/LFVN_06-10_20-10_Labled.xlsx"  # Thay bằng đường dẫn file thực tế
    data_by_folder = read_excel_to_dict_by_folder(file_path)

    # In ra để kiểm tra
    for folder, items in data_by_folder.items():
        print(f"\n📁 Folder: {folder}")
        for item in items:
            print(items)
            # print(f"  - Camera: {item['Camera name']}, Video: {item['Video name']}, Event: {item['Event Type']}")

    # # Truy vấn theo folder name
    # target_folder = "your_target_folder_name"
    # if target_folder in data_by_folder:
    #     print(f"\n✅ Found {len(data_by_folder[target_folder])} records in folder '{target_folder}':")
    #     for rec in data_by_folder[target_folder]:
    #         print(rec)
    # else:
    #     print(f"\n❌ No records found for folder '{target_folder}'")