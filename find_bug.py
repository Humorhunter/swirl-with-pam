import json
from pathlib import Path

# 修改为你实际的路径
base_dir = Path("/home/huangyt24-srt/swirl/datasets/pico-banana-400k")
jsonl_path = base_dir / "sft.jsonl" # 或者是你传入的 data_file_path

with open(jsonl_path, 'r') as f:
    first_line = f.readline()
    data = json.loads(first_line)
    
    in_img = base_dir / "images" / "openimages" / data["open_image_input_url"]
    out_img = base_dir / "images" / "sft" / data["output_image"]
    
    print(f"JSON Keys: {list(data.keys())}")
    print(f"Input Path: {in_img} | Exists: {in_img.exists()}")
    print(f"Output Path: {out_img} | Exists: {out_img.exists()}")