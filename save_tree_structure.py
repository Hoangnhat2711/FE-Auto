#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script để chỉ lưu cấu trúc cây thư mục vào một file txt
"""

import os
from datetime import datetime

def save_tree_structure(directory_path, output_file):
    """
    Lưu chỉ cấu trúc cây thư mục vào một file txt
    
    Args:
        directory_path (str): Đường dẫn đến thư mục cần xử lý
        output_file (str): Đường dẫn file txt đầu ra
    """
    print(f"Đang xử lý thư mục: {directory_path}")
    print(f"File đầu ra: {output_file}")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        # Ghi tiêu đề
        f.write("="*80 + "\n")
        f.write(f"CẤU TRÚC CÂY THƯ MỤC\n")
        f.write(f"Thư mục gốc: {directory_path}\n")
        f.write(f"Thời gian tạo: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*80 + "\n\n")
        
        # Hàm đệ quy để in cây thư mục
        def print_directory_tree(path, prefix=""):
            try:
                items = sorted(os.listdir(path))
                for i, item in enumerate(items):
                    item_path = os.path.join(path, item)
                    is_last = i == len(items) - 1
                    current_prefix = "└── " if is_last else "├── "
                    next_prefix = "    " if is_last else "│   "
                    
                    # Thêm thông tin về kích thước file
                    if os.path.isfile(item_path):
                        size = os.path.getsize(item_path)
                        if size < 1024:
                            size_str = f"{size} B"
                        elif size < 1024*1024:
                            size_str = f"{size/1024:.1f} KB"
                        elif size < 1024*1024*1024:
                            size_str = f"{size/(1024*1024):.1f} MB"
                        else:
                            size_str = f"{size/(1024*1024*1024):.1f} GB"
                        
                        file_info = f"{item} ({size_str})"
                    else:
                        file_info = item
                    
                    f.write(f"{prefix}{current_prefix}{file_info}\n")
                    
                    if os.path.isdir(item_path) and not os.path.islink(item_path):
                        print_directory_tree(item_path, prefix + next_prefix)
            except PermissionError:
                f.write(f"{prefix}[Không thể truy cập: PermissionError]\n")
        
        print_directory_tree(directory_path)
    
    print(f"Hoàn thành! Đã lưu vào file: {output_file}")

if __name__ == "__main__":
    # Thư mục cần xử lý
    experiments_dir = "/Users/tranhoangnhat/Downloads/Automation_test_tool_v1/experiments"
    
    # File đầu ra
    output_file = "/Users/tranhoangnhat/Downloads/Automation_test_tool_v1/experiments_tree_structure.txt"
    
    # Gọi hàm xử lý
    save_tree_structure(experiments_dir, output_file)
