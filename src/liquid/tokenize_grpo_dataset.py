import argparse
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import PIL
import torch
from PIL import Image
from tqdm import tqdm

from transformers import AutoTokenizer
from datasets import Dataset

from image_tokenizer import ChameleonImageTokenizer
from utils import tokenizer_image_token, LIQUID_IMAGE_TOKEN_INDEX, expand2square
from data.dataset_picobanana400k import PicoBanana400KEditingDataset
from data.dataset_video import UnsupervisedVideoEditingDataset
from data.dataset_aurora import AURORAForwardDynamicsDataset
from data.dataset_vidgen import UnsupervisedVIDGen1MEditingDataset
from liquid.VQA_Eval.conversation import conv_templates

class LiquidGRPOPreprocessor:
    """
    Preprocesses datasets for Liquid GRPO Training.
    Supports two modes:

    1. MODE 'fdp':
       - Policy: Generates Next Image (Target) given Source + Action.
       - Reward: IDP Model (Predicts Action likelihood given Source + Gen Target).
       - Output: fdp_prompt_ids, action_ids

    2. MODE 'idp':
       - Policy: Generates Action Text given Source + Target Images.
       - Reward: FDP Model (Predicts Target likelihood given Source + Gen Action).
       - Output: idp_prompt_ids, source_image_ids, target_image_ids
    """

    def __init__(self, model_path: str, vae_config_path: str, vae_checkpoint_path: str, device: str = "cuda"):
        self.device = device

        self.text_tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='left')
        self.vocab_size = len(self.text_tokenizer)

        self.image_tokenizer = ChameleonImageTokenizer(
            cfg_path=vae_config_path,
            ckpt_path=vae_checkpoint_path,
            device=device
        )
        self.image_vocab_offset = self.vocab_size

        print(f"Initialized Preprocessor. Text Vocab: {self.vocab_size}")

    def _prepare_image(self, image: Image.Image) -> Image.Image:
        """Standard Liquid Image Preprocessing"""
        image = image.convert('RGB')
        image = expand2square(image, (122, 116, 104))
        image = image.resize((512, 512), PIL.Image.LANCZOS)
        return image

    def _tokenize_image(self, image: Image.Image) -> torch.Tensor:
        """Encodes image to discrete tokens with offset. Returns CPU tensor."""
        with torch.no_grad():
            vq_codes = self.image_tokenizer.encode([image])[0]
        return vq_codes.cpu() + self.image_vocab_offset


    def sample_fdp_instructions(self):
        instructions = [
            "Modify the provided image based on the given instruction:",
            "Make changes to the image following the instruction:",
            "Alter the given image as described in the instruction:",
            "Update the image according to the specified instruction:",
            "Transform the provided image following the instruction:",
            "Apply the instruction to edit the given image:",
            "Adjust the image based on the provided instruction:",
            "Carry out the edits on the image as instructed:",
            "Revise the given image according to the instruction:",
            "Follow the instruction to modify the provided image:"
        ]
        return random.choice(instructions)

    def _process_sample_fdp(self, raw_sample: Dict[str, Union[Image.Image, str]]) -> Optional[Dict[str, Any]]:
        """
        Processing for FDP Policy Training.
        Policy Input: <boi>Img1<eoi> \n Instr Action <boi> -> Generates Img2
        """
        try:
            input_image = raw_sample["input_image"]
            textual_action = raw_sample["textual_action"]
        except KeyError:
            return None

        input_image_proc = self._prepare_image(input_image)
        input_vq_codes = self._tokenize_image(input_image_proc)

        instruction = self.sample_fdp_instructions()
        text_prompt = f'<boi><image><eoi>\n{instruction} {textual_action}<boi>' # mark: single action, no <eoi> after action

        text_ids = tokenizer_image_token(
            text_prompt,
            self.text_tokenizer,
            LIQUID_IMAGE_TOKEN_INDEX,
            return_tensors='pt'
        )

        image_token_idx = torch.where(text_ids == LIQUID_IMAGE_TOKEN_INDEX)[0]
        if image_token_idx.numel() == 0:
            return None
        image_token_idx = image_token_idx[0].item()

        fdp_prompt_ids = torch.cat([
            text_ids[:image_token_idx],
            input_vq_codes,
            text_ids[image_token_idx+1:]
        ], dim=0)

        action_ids = self.text_tokenizer.encode(textual_action, add_special_tokens=False)

        return {
            "fdp_prompt_ids": fdp_prompt_ids.numpy(),
            "action_ids": np.array(action_ids),
            "raw_action": textual_action
        }


    def sample_idp_instructions(self):
        instructions = [
            "Given two consecutive images, identify and briefly describe the action that most likely caused the change from the first to the second. Use clear, concise natural language to explain the state transition.",
            "You will receive a pair of sequential images. Your goal is to infer the action that occurred between them and summarize it in a short, natural language description highlighting the key change.",
            "Observe the two provided images in order. Determine the most probable action that led from the first image to the second, and describe it clearly and succinctly in natural language.",
            "Given two consecutive visual observations, infer what action took place between them. Express this action in a concise natural language description capturing the essential change.",
            "You are shown two sequential frames. Identify the likely action that occurred between them and describe it briefly in natural language, focusing on the key transformation.",
            "Look at the two images in sequence and deduce the action that caused the transition. Provide a concise, natural language description that explains the change.",
            "Given a past and a next image, infer the action responsible for the transition and describe it succinctly in natural language, highlighting the critical difference.",
            "You have two sequential images. Determine the action that occurred between them and summarize it in a brief, clear natural language statement that captures the main change.",
            "Observe the images in order and identify the most likely action that caused the transition. Describe this action concisely in natural language, emphasizing the key differences.",
            "Given a pair of sequential visual observations, infer the action that explains the change and describe it in a short, clear natural language sentence highlighting the essential effect."
        ]
        return random.choice(instructions)

    def _process_sample_idp(self, raw_sample: Dict[str, Union[Image.Image, str]]) -> Optional[Dict[str, Any]]:
        """
        Processing for IDP Policy Training.
        Policy Input: User: <boi>Img1<eoi><boi>Img2<eoi> Instr Model: -> Generates Action
        Reward Input: Img1, Img2 (For Frozen FDP to evaluate action)
        """
        try:
            input_image = raw_sample["input_image"]
            output_image = raw_sample["output_image"]
            textual_action = raw_sample["textual_action"]
        except KeyError:
            return None

        input_image_proc = self._prepare_image(input_image)
        output_image_proc = self._prepare_image(output_image)

        input_vq_codes = self._tokenize_image(input_image_proc)
        output_vq_codes = self._tokenize_image(output_image_proc)

        vq_codes_list = [input_vq_codes, output_vq_codes]

        instruction = self.sample_idp_instructions()

        prompt_content = '<boi><image><eoi>' * 2 + '\n' + instruction # mark: 2 images, no <eoi> after instruction, model generates action text

        conv = conv_templates['gemma'].copy()
        conv.append_message(conv.roles[0], prompt_content)
        conv.append_message(conv.roles[1], None)
        text_prompt = conv.get_prompt()

        text_ids = tokenizer_image_token(
            text_prompt,
            self.text_tokenizer,
            LIQUID_IMAGE_TOKEN_INDEX,
            return_tensors='pt'
        )

        image_token_indices = [-1] + torch.where(text_ids == LIQUID_IMAGE_TOKEN_INDEX)[0].tolist() + [text_ids.shape[0]]

        if len(vq_codes_list) != (len(image_token_indices) - 2):
            return None

        cur_prefix_ids = []
        for i in range(len(vq_codes_list) + 1):
            cur_prefix_ids.append(text_ids[image_token_indices[i]+1 : image_token_indices[i+1]])
            if i < len(vq_codes_list):
                cur_prefix_ids.append(vq_codes_list[i])

        idp_prompt_ids = torch.cat(cur_prefix_ids, dim=0)

        action_ids = self.text_tokenizer.encode(textual_action, add_special_tokens=False)

        return {
            "idp_prompt_ids": idp_prompt_ids.numpy(),
            "source_image_ids": input_vq_codes.numpy(),
            "target_image_ids": output_vq_codes.numpy(),
            "action_ids": np.array(action_ids)
        }

    # ------------------------------------------------------------------ #
    # 序列化模式方法 (window_size > 1)
    # ------------------------------------------------------------------ #

    def sample_sequence_fdp_instructions(self):
        """FDP 指令，适用于含历史上下文的场景"""
        instructions = [
            "Given the history above, modify the provided image based on the given instruction:",
            "Considering the sequence so far, make changes to the image following the instruction:",
            "Taking the context into account, alter the given image as described:",
            "Based on the observed history, update the image according to the instruction:",
        ]
        return random.choice(instructions)

    def sample_sequence_idp_instructions(self):
        """IDP 指令，适用于观测序列推断最后一步动作"""
        instructions = [
            "Given the sequence of consecutive images, identify the action that most likely caused the change in the final step. Use clear, concise natural language.",
            "Observe the sequential images in order. Determine the action responsible for the last transition and describe it succinctly.",
            "You are shown a series of frames. Infer what action occurred in the final step and describe it briefly in natural language.",
            "Given the sequential visual observations, deduce the action that explains the last change and describe it concisely.",
        ]
        return random.choice(instructions)

    def _process_sequence_fdp(self, raw_sample: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        序列化 FDP 模式。

        输入 raw_sample 格式（来自 SequenceVideoEditingDataset）:
          {
              "input_images": List[PIL.Image],   # [X_0, ..., X_{K-1}], 长度 = window_size
              "actions":      List[str],          # [a_0, ..., a_{K-2}], 长度 = window_size - 1
              "target_action": str,               # a_{K-1}
              "target_image": PIL.Image,          # X_K
          }

        Prompt 格式（简洁版）:
          <boi>Img0<eoi><boi>Img1<eoi>...<boi>Img_{K-1}<eoi>
          Previous actions: a_0, a_1, ..., a_{K-2}
          {instruction} a_{K-1}<boi>

        生成: Img_K (1024 图像 token)
        奖励: 用冻结 IDM 评估 P(a_{K-1} | Img_0..K-1, Img_K_pred)
        """
        try:
            input_images = raw_sample["input_images"]
            history_actions = raw_sample["actions"]
            current_action = raw_sample["target_action"]
        except KeyError as e:
            return None

        K = len(input_images)  # window_size

        # Step 1: tokenize 所有历史图像
        image_tokens = []
        for img in input_images:
            img_proc = self._prepare_image(img)
            vq_codes = self._tokenize_image(img_proc)
            image_tokens.append(vq_codes)

        # Step 2: 构建文本 prompt
        img_placeholders = '<boi><image><eoi>' * K

        if history_actions:
            action_history_str = ", ".join(history_actions)
            text_prompt = f'{img_placeholders}\nPrevious actions: {action_history_str}\n'
        else:
            text_prompt = f'{img_placeholders}\n'

        instruction = self.sample_sequence_fdp_instructions()
        text_prompt += f'{instruction} {current_action}<boi>'

        # Step 3: tokenize + 替换 <image> 占位为 VQ codes
        text_ids = tokenizer_image_token(
            text_prompt,
            self.text_tokenizer,
            LIQUID_IMAGE_TOKEN_INDEX,
            return_tensors='pt'
        )

        image_token_indices = torch.where(text_ids == LIQUID_IMAGE_TOKEN_INDEX)[0]
        if len(image_token_indices) != len(image_tokens):
            return None

        # 交替拼接: 文本段 → VQ code → 文本段 → VQ code → ...
        segments = []
        prev_end = 0
        for i, img_idx in enumerate(image_token_indices):
            segments.append(text_ids[prev_end:img_idx])
            segments.append(image_tokens[i])
            prev_end = img_idx + 1
        segments.append(text_ids[prev_end:])  # 剩余文本（含 <boi> 生成起始标记）

        fdp_prompt_ids = torch.cat(segments, dim=0)
        action_ids = self.text_tokenizer.encode(current_action, add_special_tokens=False)

        return {
            "fdp_prompt_ids": fdp_prompt_ids.numpy(),
            "action_ids": np.array(action_ids),
            "raw_action": current_action,
        }

    def _process_sequence_idp(self, raw_sample: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        序列化 IDP 模式。

        输入 raw_sample 格式:
          {
              "input_images": List[PIL.Image],  # [X_0, ..., X_{K-1}], 长度 = window_size
              "actions":      List[str],         # [a_0, ..., a_{K-2}], 长度 = window_size - 1
              "target_action": str,              # a_{K-1}
              "target_image": PIL.Image,         # X_K
          }

        Prompt 格式:
          <boi>Img0<eoi><boi>Img1<eoi>...<boi>Img_K<eoi>
          Given the sequence of consecutive images, ...<eos>

        生成: a_{K-1} (文本)
        """
        try:
            input_images = raw_sample["input_images"]      # [X_0, ..., X_{K-1}]
            target_image = raw_sample["target_image"]      # X_K
            target_action = raw_sample["target_action"]    # a_{K-1}
        except KeyError as e:
            return None

        # IDP 需要 K+1 张图 (历史 + 目标)
        all_images = list(input_images) + [target_image]
        K_plus_1 = len(all_images)

        # Step 1: tokenize 所有图像
        all_image_tokens = []
        for img in all_images:
            img_proc = self._prepare_image(img)
            vq_codes = self._tokenize_image(img_proc)
            all_image_tokens.append(vq_codes)

        # Step 2: 构建文本 prompt
        instruction = self.sample_sequence_idp_instructions()
        img_placeholders = '<boi><image><eoi>' * K_plus_1
        prompt_content = f'{img_placeholders}\n{instruction}'

        # 与现有 IDP 一致的 Gemma 对话模板
        conv = conv_templates['gemma'].copy()
        conv.append_message(conv.roles[0], prompt_content)
        conv.append_message(conv.roles[1], None)
        text_prompt = conv.get_prompt()

        # Step 3: tokenize + 替换 <image> 占位
        text_ids = tokenizer_image_token(
            text_prompt,
            self.text_tokenizer,
            LIQUID_IMAGE_TOKEN_INDEX,
            return_tensors='pt'
        )

        image_token_indices = [-1] + torch.where(text_ids == LIQUID_IMAGE_TOKEN_INDEX)[0].tolist() + [text_ids.shape[0]]

        if len(all_image_tokens) != (len(image_token_indices) - 2):
            return None

        segments = []
        for i in range(len(all_image_tokens) + 1):
            segments.append(text_ids[image_token_indices[i] + 1 : image_token_indices[i + 1]])
            if i < len(all_image_tokens):
                segments.append(all_image_tokens[i])

        idp_prompt_ids = torch.cat(segments, dim=0)
        action_ids = self.text_tokenizer.encode(target_action, add_special_tokens=False)

        return {
            "idp_prompt_ids": idp_prompt_ids.numpy(),
            "source_image_ids": all_image_tokens[0].numpy() if all_image_tokens else np.array([]),
            "target_image_ids": all_image_tokens[-1].numpy() if all_image_tokens else np.array([]),
            "action_ids": np.array(action_ids),
        }

    # ------------------------------------------------------------------ #
    # ThreeBody: 全轨迹 tokenization 方法
    # 输入格式（来自 PhysicsTrajectoryDataset）:
    #   {
    #       "past_images":    List[PIL.Image],    # [O_{t-K}, ..., O_t]
    #       "past_actions":   List[str],           # [A_{t-K}, ..., A_t]
    #       "future_images":  List[PIL.Image],    # [O_{t+1}, ..., O_{t+N}]
    #       "future_actions": List[str],           # [A_{t+1}, ..., A_{t+N}]
    #   }
    # ------------------------------------------------------------------ #

    def _tokenize_trajectory_fdm(self, raw_sample: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        FDM 全轨迹 tokenize。

        输入: past_images + past_actions + future_images
        Prompt 格式（交错，因果正确）:
          <boi>O_{t-K}<eoi>  Action: A_{t-K}
          <boi>O_{t-K+1}<eoi>  Action: A_{t-K+1}
          ...
          <boi>O_t<eoi>  Action: A_t
          Predict the next observations:<boi>
        → 生成: O_{t+1}_pred<eoi>O_{t+2}_pred<eoi>...O_{t+N}_pred<eoi>
        """
        try:
            past_images = raw_sample["past_images"]
            past_actions = raw_sample["past_actions"]
            future_images = raw_sample["future_images"]
        except KeyError:
            return None

        # tokenize 所有图像
        past_tokens = [self._tokenize_image(self._prepare_image(img)) for img in past_images]
        future_tokens = [self._tokenize_image(self._prepare_image(img)) for img in future_images]

        # 构建 prompt: 交错过去图+动作
        prompt_parts = []
        for i in range(len(past_images)):
            prompt_parts.append(f'<boi><image><eoi>  Action: {past_actions[i]}')
        prompt_parts.append("Predict the next observations:<boi>")
        text_prompt = "\n".join(prompt_parts)

        text_ids = tokenizer_image_token(text_prompt, self.text_tokenizer, LIQUID_IMAGE_TOKEN_INDEX, return_tensors='pt')
        img_indices = torch.where(text_ids == LIQUID_IMAGE_TOKEN_INDEX)[0]
        if len(img_indices) != len(past_tokens):
            return None

        segments = []
        prev = 0
        for i, idx in enumerate(img_indices):
            segments.append(text_ids[prev:idx])
            segments.append(past_tokens[i])
            prev = idx + 1
        segments.append(text_ids[prev:])  # "...<boi>"
        prompt_ids = torch.cat(segments, dim=0)

        # 构建完整生成目标序列（含 <eoi>）
        eoi_id = self.text_tokenizer.encode('<eoi>')[-1]
        target_parts = []
        for ft in future_tokens:
            target_parts.append(torch.cat([ft, torch.tensor([eoi_id])], dim=0))
        target_ids = torch.cat(target_parts, dim=0)

        # action_ids: 所有未来动作拼接（用于 reward 计算）
        action_str = " ".join(raw_sample["future_actions"])
        action_ids = self.text_tokenizer.encode(action_str, add_special_tokens=False)

        return {
            "fdp_prompt_ids": prompt_ids.numpy(),
            "action_ids": np.array(action_ids),
            "target_image_ids": future_tokens[-1].numpy() if future_tokens else np.array([]),
        }

    def _tokenize_trajectory_idm(self, raw_sample: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        IDM 全轨迹 tokenize。

        Prompt:
          <boi>O_{t-K}<eoi><boi>O_{t-K+1}<eoi>...<boi>O_t<eoi>
          <boi>O_{t+1}<eoi><boi>O_{t+2}<eoi>...<boi>O_{t+N}<eoi>
          Infer the actions:<eos>
        → 生成: A_{t+1}  A_{t+2}  ...  A_{t+N}
        """
        try:
            past_images = raw_sample["past_images"]
            future_images = raw_sample["future_images"]
            future_actions = raw_sample["future_actions"]
        except KeyError:
            return None

        all_images = past_images + future_images
        all_tokens = [self._tokenize_image(self._prepare_image(img)) for img in all_images]

        prompt_text = '<boi><image><eoi>' * len(all_images) + "\nInfer the actions:<eos>"
        text_ids = tokenizer_image_token(prompt_text, self.text_tokenizer, LIQUID_IMAGE_TOKEN_INDEX, return_tensors='pt')
        img_indices = [-1] + torch.where(text_ids == LIQUID_IMAGE_TOKEN_INDEX)[0].tolist() + [text_ids.shape[0]]

        if len(all_tokens) != (len(img_indices) - 2):
            return None

        segments = []
        for i in range(len(all_tokens) + 1):
            segments.append(text_ids[img_indices[i] + 1 : img_indices[i + 1]])
            if i < len(all_tokens):
                segments.append(all_tokens[i])
        prompt_ids = torch.cat(segments, dim=0)

        action_str = " ".join(future_actions)
        action_ids = self.text_tokenizer.encode(action_str, add_special_tokens=False)

        return {
            "idp_prompt_ids": prompt_ids.numpy(),
            "action_ids": np.array(action_ids),
            "source_image_ids": all_tokens[0].numpy() if all_tokens else np.array([]),
            "target_image_ids": all_tokens[-1].numpy() if all_tokens else np.array([]),
        }

    def _tokenize_trajectory_pam(self, raw_sample: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        PAM 全轨迹 tokenize。

        Prompt:
          Action history: A_{t-K}  A_{t-K+1}  ...  A_t
          Predict the next actions:<eos>
        → 生成: A_{t+1}  A_{t+2}  ...  A_{t+N}
        """
        try:
            past_actions = raw_sample["past_actions"]
            future_actions = raw_sample["future_actions"]
        except KeyError:
            return None

        past_str = "  ".join(past_actions)
        prompt_text = f"Action history: {past_str}\nPredict the next actions:<eos>"
        prompt_ids = self.text_tokenizer.encode(prompt_text, add_special_tokens=False)
        prompt_ids = torch.tensor(prompt_ids, dtype=torch.long)

        action_str = "  ".join(future_actions)
        action_ids = self.text_tokenizer.encode(action_str, add_special_tokens=False)

        return {
            "pam_prompt_ids": prompt_ids.numpy(),
            "action_ids": np.array(action_ids),
        }


    def process_dataset(self, dataset: Any, output_dir: Path, mode: str,
                        window_size: int = 1,
                        trajectory: bool = False,
                        debug_sample_size: Optional[int] = None):
        if trajectory:
            raise RuntimeError(
                "Legacy trajectory tokenization in tokenize_grpo_dataset.py is "
                "deprecated because it does not share the canonical FDM prompt "
                "contract. Use scripts/build_trajectory_data.py instead."
            )
        output_dir.mkdir(parents=True, exist_ok=True)

        indices = range(len(dataset))
        if debug_sample_size:
            indices = range(min(len(dataset), debug_sample_size))

        data_dict = defaultdict(list)

        print(f"Processing {len(indices)} samples (Mode: {mode}, window_size={window_size}, trajectory={trajectory})...")

        success_count = 0
        for i in tqdm(indices):
            raw_sample = dataset[i]

            if trajectory:
                # ThreeBody 全轨迹模式
                if mode == "fdm":
                    processed = self._tokenize_trajectory_fdm(raw_sample)
                elif mode == "idm":
                    processed = self._tokenize_trajectory_idm(raw_sample)
                elif mode == "pam":
                    processed = self._tokenize_trajectory_pam(raw_sample)
                else:
                    raise ValueError(f"Invalid mode for trajectory: {mode}")
            elif window_size == 1:
                # 单步模式（原始行为）
                if mode == "fdp":
                    processed = self._process_sample_fdp(raw_sample)
                elif mode == "idp":
                    processed = self._process_sample_idp(raw_sample)
                else:
                    raise ValueError("Invalid mode")
            else:
                # 序列输入模式
                if mode == "fdp":
                    processed = self._process_sequence_fdp(raw_sample)
                elif mode == "idp":
                    processed = self._process_sequence_idp(raw_sample)
                else:
                    raise ValueError("Invalid mode")

            if processed:
                for k, v in processed.items():
                    data_dict[k].append(v)
                success_count += 1

        if success_count == 0:
            raise ValueError("No samples processed successfully.")

        print(f"Saving {success_count} samples to {output_dir}")
        hf_dataset = Dataset.from_dict(data_dict)
        hf_dataset.save_to_disk(str(output_dir))

def main():
    parser = argparse.ArgumentParser(description="Liquid GRPO Dataset Preprocessing")

    parser.add_argument('--dataset', type=str, required=True, choices=['pico-banana', 'aurora', 'mit', 'ucf', 'kinetics', 'vidgen-1m'])
    parser.add_argument('--base_dir', type=Path, required=True)
    parser.add_argument('--subset', type=str, default="default", help="Subset for Aurora/Pico")

    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--vae_config_path', type=str, required=True)
    parser.add_argument('--vae_checkpoint_path', type=str, required=True)

    parser.add_argument('--output_dir_name', type=str, required=True)
    parser.add_argument('--debug_sample_size', type=int, default=None)
    parser.add_argument('--device', type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument('--mode', type=str, required=True,
                        choices=['fdp', 'idp', 'fdm', 'idm', 'pam'],
                        help="fdp/idp: single-step modes. fdm/idm/pam: three-body trajectory modes.")

    parser.add_argument('--min_likelihood_filter', type=float, default=-2.0,
                        help="Only use for our annotated video dataset.")

    parser.add_argument('--annotation_file', type=str, required=False, default=None,
                        help="Name for annotated files.")

    parser.add_argument('--window_size', type=int, default=1,
                        help="Number of historical context steps. 1 = single step (default).")

    parser.add_argument('--trajectory', action='store_true',
                        help="Enable three-body trajectory mode (full seq in + seq out). "
                             "Requires context_len and gen_len via --context_len/--gen_len.")
    parser.add_argument('--context_len', type=int, default=2,
                        help="Past context steps for trajectory mode.")
    parser.add_argument('--gen_len', type=int, default=2,
                        help="Future generation steps for trajectory mode.")

    args = parser.parse_args()

    OUTPUT_DIR = args.base_dir / args.output_dir_name

    preprocessor = LiquidGRPOPreprocessor(
        model_path=args.model_path,
        vae_config_path=args.vae_config_path,
        vae_checkpoint_path=args.vae_checkpoint_path,
        device=args.device
    )

    # ---------- 数据加载 ---------- #
    if args.trajectory:
        # ThreeBody 全轨迹模式
        if args.dataset not in ["ucf", "kinetics", "mit"]:
            raise NotImplementedError(f"Trajectory mode not implemented for {args.dataset}")
        from data.dataset_video import PhysicsTrajectoryDataset
        print(f"Loading trajectory dataset: context={args.context_len}, gen={args.gen_len}")
        dataset = PhysicsTrajectoryDataset(
            base_dir=args.base_dir,
            context_len=args.context_len,
            gen_len=args.gen_len,
            datasets_to_load=[args.dataset],
            min_likelihood=args.min_likelihood_filter,
        )
        preprocessor.process_dataset(
            dataset=dataset,
            output_dir=OUTPUT_DIR,
            mode=args.mode,
            trajectory=True,
            debug_sample_size=args.debug_sample_size,
        )
        return
    elif args.window_size > 1 and args.dataset in ["ucf", "kinetics", "mit"]:
        # 序列模式：使用滑窗加载
        from data.dataset_video import SequenceVideoEditingDataset
        dataset = SequenceVideoEditingDataset(
            base_dir=args.base_dir,
            window_size=args.window_size,
            datasets_to_load=[args.dataset],
            min_likelihood=args.min_likelihood_filter,
        )
    elif args.window_size > 1:
        raise NotImplementedError(
            f"Sequence mode (window_size={args.window_size}) is not implemented "
            f"for dataset '{args.dataset}'. Only video datasets (ucf, kinetics, mit) "
            "support sequence input currently."
        )
    elif args.dataset == "pico-banana":
        data_path = args.base_dir / "sft.jsonl"
        dataset = PicoBanana400KEditingDataset(
            data_file_path=data_path,
            base_dir=args.base_dir
        )
    elif args.dataset == "aurora":
        dataset = AURORAForwardDynamicsDataset(
            dataset_name=args.subset,
            base_dir=args.base_dir
        )
    elif args.dataset in ["ucf", "kinetics", "mit"]:
        dataset = UnsupervisedVideoEditingDataset(
            base_dir=args.base_dir,
            datasets_to_load=[args.dataset],
            min_likelihood=args.min_likelihood_filter
        )
    elif args.dataset in ["vidgen-1m"]:
        dataset = UnsupervisedVIDGen1MEditingDataset(
            base_dir=args.base_dir,
            min_likelihood=-2.0,
            annotation_file=args.annotation_file
        )
    else:
        raise NotImplementedError("Dataset not supported")

    preprocessor.process_dataset(
        dataset=dataset,
        output_dir=OUTPUT_DIR,
        mode=args.mode,
        window_size=args.window_size,
        debug_sample_size=args.debug_sample_size
    )

if __name__ == "__main__":
    main()
