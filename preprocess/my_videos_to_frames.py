
import os
import cv2
from glob import glob
from tqdm import tqdm
import argparse
from pathlib import Path

def video_to_frames(video_path: Path, output_dir: Path):
    """
    Extracts frames from a single video and saves them as motion_XXX.jpg.
    """
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Warning: Could not open video file {video_path}")
            return

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_filename = output_dir / f"motion_{frame_count:03d}.jpg"
            cv2.imwrite(str(frame_filename), frame)
            frame_count += 1
            
        cap.release()
    except Exception as e:
        print(f"Error processing {video_path}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Convert UCF-101 videos to image frames.")
    parser.add_argument(
        "--video_root",
        type=str,
        default="/villa/huangyt24-srt/swirl/datasets/unsupervised-frames-ucf-kinetics-mit/raw_ucf_avi",
        help="Path to the directory containing UCF-101 .avi files, sorted by class."
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="/villa/huangyt24-srt/swirl/datasets/unsupervised-frames-ucf-kinetics-mit/ucf",
        help="Root directory to save the extracted frames, maintaining class structure."
    )
    args = parser.parse_args()

    video_root = Path(args.video_root)
    output_root = Path(args.output_root)

    print(f"Searching for .avi files in: {video_root}")
    video_paths = sorted(video_root.rglob("*.avi"))
    
    if not video_paths:
        print("Error: No .avi files found. Please check the --video_root path.")
        return

    print(f"Found {len(video_paths)} videos to process.")

    for video_path_str in tqdm(video_paths, desc="Converting videos to frames"):
        video_path = Path(video_path_str)
        video_class = video_path.parent.name
        video_name = video_path.stem

        # Create the target directory structure: <output_root>/<class>/<video_name>/
        frame_output_dir = output_root / video_class / video_name
        
        video_to_frames(video_path, frame_output_dir)

    print("\nConversion complete!")
    print(f"Frames saved in: {output_root}")

if __name__ == "__main__":
    main()
