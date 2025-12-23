#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script để lưu cấu trúc cây thư mục và nội dung tất cả các file vào một file txt
"""

import os
import sys
from datetime import datetime

def save_directory_to_txt(directory_path, output_file):
    """
    Lưu cấu trúc cây thư mục và nội dung tất cả các file vào một file txt
    
    Args:
        directory_path (str): Đường dẫn đến thư mục cần xử lý
        output_file (str): Đường dẫn file txt đầu ra
    """
    print(f"Đang xử lý thư mục: {directory_path}")
    print(f"File đầu ra: {output_file}")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        # Ghi tiêu đề
        f.write("="*80 + "\n")
        f.write(f"BÁO CÁO CẤU TRÚC THƯ MỤC VÀ NỘI DUNG FILE\n")
        f.write(f"Thư mục gốc: {directory_path}\n")
        f.write(f"Thời gian tạo: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*80 + "\n\n")
        
        # Lưu cấu trúc cây thư mục
        f.write("CẤU TRÚC CÂY THƯ MỤC:\n")
        f.write("-"*80 + "\n")
        
        # Hàm đệ quy để in cây thư mục
        def print_directory_tree(path, prefix=""):
            try:
                items = sorted(os.listdir(path))
                for i, item in enumerate(items):
                    item_path = os.path.join(path, item)
                    is_last = i == len(items) - 1
                    current_prefix = "└── " if is_last else "├── "
                    next_prefix = "    " if is_last else "│   "
                    
                    f.write(f"{prefix}{current_prefix}{item}\n")
                    
                    if os.path.isdir(item_path) and not os.path.islink(item_path):
                        print_directory_tree(item_path, prefix + next_prefix)
            except PermissionError:
                f.write(f"{prefix}[Không thể truy cập: PermissionError]\n")
        
        print_directory_tree(directory_path)
        f.write("\n\n")
        
        # Lưu nội dung các file
        f.write("NỘI DUNG CHI TIẾT CÁC FILE:\n")
        f.write("-"*80 + "\n\n")
        
        # Hàm đệ quy để đọc và ghi nội dung file
        def process_files(path):
            try:
                items = sorted(os.listdir(path))
                for item in items:
                    item_path = os.path.join(path, item)
                    
                    if os.path.isdir(item_path) and not os.path.islink(item_path):
                        process_files(item_path)
                    elif os.path.isfile(item_path) and not os.path.islink(item_path):
                        try:
                            # Chỉ xử lý các file văn bản (dựa trên phần mở rộng)
                            text_extensions = ['.txt', '.py', '.js', '.json', '.csv', '.md', '.html', 
                                             '.css', '.xml', '.yml', '.yaml', '.ini', '.log', '.sh',
                                             '.bat', '.cmd', '.sql', '.java', '.c', '.cpp', '.h', '.hpp',
                                             '.tsx', '.ts', '.jsx', '.php', '.rb', '.go', '.swift', '.kt',
                                             '.scala', '.r', '.m', '.pl', '.vb', '.ps1']
                            
                            _, ext = os.path.splitext(item)
                            
                            # Kiểm tra xem có phải file văn bản không hoặc không có phần mở rộng
                            if ext.lower() in text_extensions or ext == '':
                                f.write(f"FILE: {item_path}\n")
                                f.write("-"*80 + "\n")
                                
                                with open(item_path, 'r', encoding='utf-8', errors='replace') as file:
                                    content = file.read()
                                    f.write(content)
                                    if not content.endswith('\n'):
                                        f.write('\n')
                                
                                f.write("\n" + "="*80 + "\n\n")
                        except Exception as e:
                            f.write(f"FILE: {item_path}\n")
                            f.write("-"*80 + "\n")
                            f.write(f"[Không thể đọc file: {str(e)}]\n")
                            f.write("\n" + "="*80 + "\n\n")
            except PermissionError:
                f.write(f"[Không thể truy cập thư mục {path}: PermissionError]\n\n")
        
        process_files(directory_path)
    
    print(f"Hoàn thành! Đã lưu vào file: {output_file}")

if __name__ == "__main__":
    # Thư mục cần xử lý
    experiments_dir = "/Users/tranhoangnhat/Downloads/Automation_test_tool_v1/experiments"
    
    # File đầu ra
    output_file = "/Users/tranhoangnhat/Downloads/Automation_test_tool_v1/experiments_content.txt"
    
    # Gọi hàm xử lý
    save_directory_to_txt(experiments_dir, output_file)
