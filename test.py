from extract_audio_features import extract_audio_features_to_json
import os
import sys


def test(audio_path: str, output_path: str = "features.json", feature_dim: int = 128):
    """
    提取任意MP3文件的音频特征并输出为JSON

    Args:
        audio_path: MP3音频文件路径（如 Butterfly.mp3, song.mp3 等）
        output_path: 输出的JSON文件路径
        feature_dim: 特征维度 (64 或 128)
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"找不到文件: {audio_path}")

    result = extract_audio_features_to_json(
        audio_path=audio_path,
        feature_dim=feature_dim,
        output_path=output_path
    )
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(1)

    audio_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "features.json"
    test(audio_path, output_path)
