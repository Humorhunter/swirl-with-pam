from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

from torch.utils.data import Dataset
from PIL import Image

RawSample = Dict[str, Union[str, Path]]


@dataclass
class SequenceRawSample:
    """序列化样本：包含连续 K 帧观测和 K-1 条动作。

    window_size=K 时:
        input_image_paths (List[Path]) : [X_0, X_1, ..., X_{K-1}]，K 张连续历史观测
        action_sequence    (List[str]) : [a_0, a_1, ..., a_{K-2}]，K-1 条历史动作
        target_image_path  (Path)      : X_K，待预测的下一帧
        target_action      (str)       : a_{K-1}，最后一步的动作

    当 window_size=1 时退化为单步:
        input_image_paths = [X_0]
        action_sequence   = []
        target_image_path = X_1
        target_action     = a_0  (即从此帧对中提取的动作)
    """
    input_image_paths: List[Path] = field(default_factory=list)
    action_sequence: List[str] = field(default_factory=list)
    target_image_path: Path = None
    target_action: str = ""


class AbstractSequenceDynamicsDataset(Dataset, ABC):
    """
    序列化动力学数据集基类。

    每个样本包含一个长度为 window_size 的连续观测序列，
    以及 window_size-1 条历史动作，外加一个目标观测和目标动作。

    FDP 模式: 模型使用 (obs_seq + action_seq + curr_action) → 预测下一帧
    IDP 模式: 模型使用 (obs_seq + target_obs) → 预测 curr_action
    """

    def __init__(self, data: List[SequenceRawSample], window_size: int = 1):
        if not data:
            raise ValueError("Dataset cannot be initialized with an empty data list.")
        self._data = data
        self.window_size = window_size

    def __len__(self) -> int:
        return len(self._data)

    @abstractmethod
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        pass

    @staticmethod
    def _load_image(path: Union[str, Path]) -> Image.Image:
        try:
            return Image.open(path).convert("RGB")
        except FileNotFoundError:
            raise FileNotFoundError(f"Image file not found at: {path}")
        except Exception as e:
            raise IOError(f"Error loading image from {path}: {e}")

class AbstractMultimodalDynamicsDataset(Dataset, ABC):
    """
    Abstract Base Class for Multimodal Dynamics datasets.

    Ensures compliance with PyTorch and Hugging Face Trainer expectations 
    (__len__ and __getitem__) and defines the required raw data attributes.
    """
    
    def __init__(self, data: List[RawSample]):
        """
        Initializes the dataset with a pre-loaded list of data samples.
        
        Args:
            data: A list of dictionaries, where each dict contains 
                  'input_image_path', 'textual_action', and 'output_image_path'.
        """
        if not data:
            raise ValueError("Dataset cannot be initialized with an empty data list.")
        self._data = data

    def __len__(self) -> int:
        """Returns the total number of samples."""
        return len(self._data)

    @abstractmethod
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Returns a processed data sample tailored to a specific task (e.g., Fwd/Inv Dynamics).
        
        The implementation must handle:
        1. Loading the image paths.
        2. Structuring the input/target keys based on the task type.
        """
        pass

    @staticmethod
    def _load_image(path: Union[str, Path]) -> Image.Image:
        """Utility to safely load an image file."""
        try:
            return Image.open(path).convert("RGB")
        except FileNotFoundError:
            raise FileNotFoundError(f"Image file not found at: {path}")
        except Exception as e:
            raise IOError(f"Error loading image from {path}: {e}")


class ForwardDynamicsDataset(AbstractMultimodalDynamicsDataset):
    """
    Dataset for Forward Dynamics Prediction: (Input Image, Textual Action) -> Output Image.
    Used for image editing or vision-language instruction following tasks.
    
    Returns:
        A dict with keys: 'input_image', 'textual_action', 'output_image'.
    """
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Prepares the sample for the forward dynamics task.
        Loads images and returns the action text.
        """
        sample = self._data[idx]
        
        input_image = self._load_image(sample["input_image_path"])
        textual_action = sample["textual_action"]
        
        output_image = self._load_image(sample["output_image_path"])
        
        return {
            "input_image": input_image,                  
            "textual_action": textual_action,         
            "output_image": output_image,                         
        }


class InverseDynamicsDataset(AbstractMultimodalDynamicsDataset):
    """
    Dataset for Inverse Dynamics Prediction: (Input Image, Output Image) -> Textual Action.
    Used for captioning, instruction-mining, or difference-description tasks.
    
    Returns:
        A dict with keys: 'input_image', 'output_image', 'textual_action'.
    """
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Prepares the sample for the inverse dynamics task.
        Loads images and returns the action text (as the target).
        """
        sample = self._data[idx]
        
        input_image = self._load_image(sample["input_image_path"])
        output_image = self._load_image(sample["output_image_path"])
        
        textual_action = sample["textual_action"]
        
        return {
            "input_image": input_image,                  
            "output_image": output_image,                        
            "textual_action": textual_action,
        }


# ------------------------------------------------------------------ #
# ThreeBody: 全轨迹数据集类型
# ------------------------------------------------------------------ #

@dataclass
class TrajectoryRawSample:
    """完整轨迹样本：过去观测+动作，未来观测+动作。

    context_len = K+1 时:
        past_image_paths (List[Path]) : [O_{t-K}, ..., O_t], K+1 帧历史观测
        past_actions     (List[str])  : [A_{t-K}, ..., A_t], K+1 条历史动作
    gen_len = N 时:
        future_image_paths (List[Path]) : [O_{t+1}, ..., O_{t+N}], N 帧未来观测
        future_actions     (List[str])  : [A_{t+1}, ..., A_{t+N}], N 条未来动作
    """
    past_image_paths: List[Path] = field(default_factory=list)
    past_actions: List[str] = field(default_factory=list)
    future_image_paths: List[Path] = field(default_factory=list)
    future_actions: List[str] = field(default_factory=list)


class AbstractTrajectoryDataset(Dataset, ABC):
    """
    全轨迹数据集基类。

    每条样本包含完整的过去和未来窗口，三个模型共享此数据格式：
      - FDM:  输入过去 → 生成未来图像
      - IDM:  输入观测量 → 生成未来动作
      - PAM:  输入过去动作 → 生成未来动作
    """

    def __init__(self, data: List[TrajectoryRawSample],
                 context_len: int = 2, gen_len: int = 2):
        if not data:
            raise ValueError("Dataset cannot be empty.")
        self._data = data
        self.context_len = context_len
        self.gen_len = gen_len

    def __len__(self) -> int:
        return len(self._data)

    @abstractmethod
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        pass

    @staticmethod
    def _load_image(path: Union[str, Path]) -> Image.Image:
        try:
            return Image.open(path).convert("RGB")
        except FileNotFoundError:
            raise FileNotFoundError(f"Image file not found at: {path}")
        except Exception as e:
            raise IOError(f"Error loading image from {path}: {e}")