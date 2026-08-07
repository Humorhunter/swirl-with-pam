import os
import sys
import argparse
from glob import glob
from tqdm import tqdm
import cv2
import numpy as np
import torch
from PIL import Image

# --- 动态添加项目根目录到 sys.path ---
# 这使得我们可以导入项目内的模块，比如 ImageTokenizer
# 假设此脚本位于 swirl/preprocess/
try:
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    # 将 vision_tokenizers/chameleon 和项目根目录都加入路径
    # 因为 ImageTokenizer 依赖 chameleon.inference.vqgan
    sys.path.insert(0, os.path.join(project_root, 'vision_tokenizers/chameleon'))
    sys.path.insert(0, project_root)
    from chameleon.inference.image_tokenizer import ImageTokenizer
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保此脚本位于 swirl/preprocess/ 目录下，")
    print("或者将 'swirl' 和 'swirl/vision_tokenizers/chameleon' 目录添加到 PYTHONPATH。")
    sys.exit(1)
# --- 路径设置结束 ---


def tokenize_video(video_path, tokenizer, frame_skip=4):
    """
    从视频中提取帧，并使用 ImageTokenizer 进行分词。
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"警告：无法打开视频文件 {video_path}")
        return None

    tokens_list = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 每隔 frame_skip 帧处理一次
        if frame_count % frame_skip == 0:
            # OpenCV 读取的是 BGR 格式，ImageTokenizer 需要 RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            
            # 使用 ImageTokenizer 进行分词
            # img_tokens_from_pil 返回的是一个 torch.Tensor
            img_toks_tensor = tokenizer.img_tokens_from_pil(pil_image)
            
            # 将 tensor 转换为 numpy array 并添加到列表
            tokens_list.append(img_toks_tensor.cpu().numpy().flatten())
        
        frame_count += 1
        
    cap.release()
    
    if not tokens_list:
        return None
        
    # 将所有帧的 tokens 连接成一个序列
    return np.concatenate(tokens_list)


def main():
    parser = argparse.ArgumentParser(description="使用 Chameleon ImageTokenizer 对 UCF-101 视频进行分词")
    parser.add_argument(
        "--ucf_dir",
        type=str,
        default="/villa/huangyt24-srt/swirl/datasets/unsupervised-frames-ucf-kinetics-mit/tokenized_liquid_ucf_grpo/UCF-101",
        help="解压后的 UCF-101 视频文件夹路径"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/villa/huangyt24-srt/swirl/datasets/unsupervised-frames-ucf-kinetics-mit/tokenized_liquid_ucf_grpo/tokenized_chameleon",
        help="保存分词结果 (.npy 文件) 的目录"
    )
    parser.add_argument(
        "--chameleon_root",
        type=str,
        default="/villa/huangyt24-srt/swirl/vision_tokenizers/chameleon",
        help="Chameleon VQGAN 模型和配置所在的根目录"
    )
    parser.add_argument(
        "--frame_skip",
        type=int,
        default=4,
        help="每隔多少帧进行一次采样"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 初始化 ImageTokenizer
    config_path = os.path.join(args.chameleon_root, "vqgan.yaml")
    ckpt_path = os.path.join(args.chameleon_root, "vqgan.ckpt")
    print("正在加载 ImageTokenizer...")
    tokenizer = ImageTokenizer(cfg_path=config_path, ckpt_path=ckpt_path, device=device)
    print("Tokenizer 加载完成。")

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 查找所有 .avi 视频文件
    video_files = sorted(glob(os.path.join(args.ucf_dir, "*", "*.avi")))
    print(f"找到 {len(video_files)} 个视频文件。")

    manifest_path = os.path.join(os.path.dirname(args.output_dir), "manifest_ucf_chameleon.txt")
    
    with open(manifest_path, "w") as f_manifest:
        for video_path in tqdm(video_files, desc="正在分词"):
            # 生成输出文件名，格式为 "类别_视频名.npy"
            video_class = os.path.basename(os.path.dirname(video_path))
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            output_filename = f"{video_class}_{video_name}.npy"
            output_path = os.path.join(args.output_dir, output_filename)

            # 如果文件已存在，则跳过，但仍在 manifest 中记录
            if os.path.exists(output_path):
                f_manifest.write(f"{output_path}\n")
                continue

            # 分词
            tokens = tokenize_video(video_path, tokenizer, args.frame_skip)

            # 保存结果
            if tokens is not None and len(tokens) > 0:
                np.save(output_path, tokens)
                f_manifest.write(f"{output_path}\n")
            else:
                print(f"警告：未能从 {video_path} 生成分词结果。")

    print(f"分词完成！结果保存在: {args.output_dir}")
    print(f"清单文件保存在: {manifest_path}")


if __name__ == "__main__":
    main()