"""
音频特征提取脚本 - 仅支持MP3格式
输出格式：A_full，形状 (L, d_a)
- L = 动作帧数（12Hz，持续S秒则L≈12S）
- d_a = 固定维度（64/128）
- 1秒12个向量，从第0秒开始
- A_full[i] 对应动作第 i 帧的音频（时间点 i/12 秒）
"""

import numpy as np
import librosa
import json
from typing import Optional, Dict, List
import os
import warnings
warnings.filterwarnings('ignore')


def extract_audio_features(audio_path: str,
                          feature_dim: int = 128,
                          duration: Optional[float] = None) -> np.ndarray:
    """
    提取MP3音频特征
    
    Args:
        audio_path: MP3音频文件路径
        feature_dim: 特征维度 (64 或 128)
        duration: 提取时长（秒），None表示提取全部
        
    Returns:
        A_full: 形状 (L, d_a) 的特征矩阵
        - L = 帧数（12Hz，持续S秒则L≈12S）
        - d_a = feature_dim
        - A_full[i] 对应时间点 i/12 秒的音频特征（从第0秒开始）
    """
    # 检查文件是否存在
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")
    
    # 检查文件格式
    if not audio_path.lower().endswith('.mp3'):
        raise ValueError(f"仅支持MP3格式，当前文件: {audio_path}")
    
    # 加载MP3音频
    sample_rate = 22050
    target_fps = 12  # 12Hz采样率：1秒12个向量
    hop_length = int(sample_rate / target_fps)  # 1837 samples per frame
    
    try:
        audio, sr = librosa.load(audio_path, sr=sample_rate, duration=duration)
    except Exception as e:
        raise RuntimeError(
            f"无法加载MP3文件 {audio_path}。\n"
            f"错误: {e}\n"
            f"提示: 请确保安装了 soundfile。安装命令: pip install soundfile"
        )
    
    # 如果指定了duration，截取音频
    if duration is not None:
        max_samples = int(duration * sample_rate)
        audio = audio[:max_samples]
    
    # 提取Mel频谱特征
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_mels=feature_dim,
        hop_length=hop_length,
        n_fft=2048,
        fmax=8000
    )
    
    # 转换为对数尺度
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    # 转置：从 (n_mels, n_frames) 到 (n_frames, n_mels)
    features = mel_db.T
    
    # 确保从第0秒开始，1秒12个向量
    # 如果指定了duration，确保帧数正确
    if duration is not None:
        target_frames = int(duration * target_fps)
        if features.shape[0] < target_frames:
            # 填充：重复最后一帧
            padding = np.repeat(features[-1:], target_frames - features.shape[0], axis=0)
            features = np.concatenate([features, padding], axis=0)
        elif features.shape[0] > target_frames:
            # 截断
            features = features[:target_frames]
    
    return features


def extract_audio_features_to_json(audio_path: str,
                                   feature_dim: int = 128,
                                   duration: Optional[float] = None,
                                   output_path: Optional[str] = None) -> Dict:
    """
    提取MP3音频特征并输出为JSON格式
    
    Args:
        audio_path: MP3音频文件路径
        feature_dim: 特征维度 (64 或 128)
        duration: 提取时长（秒），None表示提取全部
        output_path: JSON输出路径，如果为None则返回字典
        
    Returns:
        JSON格式的字典，包含：
        - shape: [L, d_a] 特征矩阵形状
        - L: 帧数
        - d_a: 特征维度
        - duration: 音频时长（秒）
        - fps: 采样率（12Hz）
        - features: 特征向量列表，每个元素对应一帧
    """
    # 提取特征
    A_full = extract_audio_features(audio_path, feature_dim, duration)
    
    L = A_full.shape[0]
    d_a = A_full.shape[1]
    actual_duration = L / 12.0
    
    # 构建JSON数据（仅包含数据，不包含说明）
    result = {
        "shape": [int(L), int(d_a)],
        "L": int(L),
        "d_a": int(d_a),
        "duration": round(actual_duration, 2),
        "fps": 12,
        "features": A_full.tolist()
    }
    
    # 如果指定了输出路径，保存到文件
    if output_path is not None:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
    
    return result