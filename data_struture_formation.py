import os
import re
import shutil

source_folder = "images/Maths/Math 12"        # folder containing original images
destination_folder = "images/Maths/Math 12 new"  # folder to copy renamed files into

os.makedirs(destination_folder, exist_ok=True)

# Function to extract number from filename
def extract_number(filename):
    m = re.search(r"(\d+)", filename)
    return int(m.group(1)) if m else float('inf')  # files without numbers go last

# get all image files
files = [f for f in os.listdir(source_folder) if f.lower().endswith((".png", ".jpg", ".jpeg"))]

# sort them numerically by number in filename
files.sort(key=extract_number)

page_number = 1

for filename in files:
    new_name = f"page_{page_number}.png"

    src_path = os.path.join(source_folder, filename)
    dest_path = os.path.join(destination_folder, new_name)

    shutil.copy(src_path, dest_path)

    print(f"{filename}  →  {new_name}")

    page_number += 1
