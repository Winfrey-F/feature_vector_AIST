"""
音频特征提取使用示例
演示如何提取12Hz采样率的音频特征向量
"""

import numpy as np
from extract_audio_features import extract_audio_features, AudioFeatureExtractor


def example_basic_usage():
    """基本使用示例"""
    print("=" * 60)
    print("示例1: 基本使用")
    print("=" * 60)
    
    # 假设有一个音频文件
    audio_path = "your_audio.wav"  # 替换为实际路径
    
    # 提取特征（128维）
    try:
        A_full = extract_audio_features(
            audio_path=audio_path,
            feature_dim=128,
            method='melspectrogram'
        )
        
        print(f"✓ 特征提取成功！")
        print(f"  特征形状: {A_full.shape}")  # (L, 128)
        print(f"  帧数 L: {A_full.shape[0]}")
        print(f"  特征维度 d_a: {A_full.shape[1]}")
        print(f"  音频时长: {A_full.shape[0] / 12:.2f} 秒")
        print(f"  采样率: 12Hz (1秒12个向量)")
        print(f"\n  对齐规则:")
        print(f"    A_full[0] 对应时间点 0/12 = 0.00 秒")
        print(f"    A_full[1] 对应时间点 1/12 = 0.08 秒")
        print(f"    A_full[12] 对应时间点 12/12 = 1.00 秒")
        
    except FileNotFoundError:
        print(f"✗ 音频文件未找到: {audio_path}")
        print("  请替换为实际的音频文件路径")


def example_fixed_duration():
    """固定时长提取示例"""
    print("\n" + "=" * 60)
    print("示例2: 提取固定时长的特征")
    print("=" * 60)
    
    audio_path = "your_audio.wav"
    duration = 10.0  # 10秒
    
    try:
        A_full = extract_audio_features(
            audio_path=audio_path,
            feature_dim=128,
            duration=duration,
            method='melspectrogram'
        )
        
        print(f"✓ 特征提取成功！")
        print(f"  目标时长: {duration} 秒")
        print(f"  特征形状: {A_full.shape}")  # (120, 128) for 10 seconds
        print(f"  帧数 L: {A_full.shape[0]} (应该是 {int(duration * 12)})")
        print(f"  验证: {A_full.shape[0] / 12:.2f} 秒")
        
        # 验证时间对齐
        print(f"\n  时间对齐验证:")
        for i in [0, 12, 24, 60, 120]:
            if i < A_full.shape[0]:
                time_point = i / 12
                print(f"    A_full[{i:3d}] 对应时间点 {time_point:5.2f} 秒")
        
    except FileNotFoundError:
        print(f"✗ 音频文件未找到: {audio_path}")


def example_different_dimensions():
    """不同维度示例"""
    print("\n" + "=" * 60)
    print("示例3: 不同特征维度")
    print("=" * 60)
    
    audio_path = "your_audio.wav"
    duration = 5.0  # 5秒
    
    for dim in [64, 128]:
        try:
            A_full = extract_audio_features(
                audio_path=audio_path,
                feature_dim=dim,
                duration=duration,
                method='melspectrogram'
            )
            
            print(f"\n  特征维度 d_a = {dim}:")
            print(f"    形状: {A_full.shape}")
            print(f"    帧数: {A_full.shape[0]} (应该是 {int(duration * 12)})")
            
        except FileNotFoundError:
            print(f"✗ 音频文件未找到: {audio_path}")
            break


def example_different_methods():
    """不同特征提取方法示例"""
    print("\n" + "=" * 60)
    print("示例4: 不同的特征提取方法")
    print("=" * 60)
    
    audio_path = "your_audio.wav"
    duration = 3.0  # 3秒
    
    methods = ['melspectrogram', 'mfcc', 'chroma', 'combined']
    
    for method in methods:
        try:
            A_full = extract_audio_features(
                audio_path=audio_path,
                feature_dim=128,
                duration=duration,
                method=method
            )
            
            print(f"\n  方法: {method}")
            print(f"    形状: {A_full.shape}")
            print(f"    特征范围: [{A_full.min():.2f}, {A_full.max():.2f}]")
            
        except FileNotFoundError:
            print(f"✗ 音频文件未找到: {audio_path}")
            break
        except Exception as e:
            print(f"✗ 方法 {method} 出错: {e}")


def example_batch_processing():
    """批量处理示例"""
    print("\n" + "=" * 60)
    print("示例5: 批量处理多个音频文件")
    print("=" * 60)
    
    audio_files = [
        "audio1.wav",
        "audio2.wav",
        "audio3.wav"
    ]
    
    feature_dim = 128
    duration = 10.0  # 统一提取10秒
    
    results = []
    
    for audio_path in audio_files:
        try:
            A_full = extract_audio_features(
                audio_path=audio_path,
                feature_dim=feature_dim,
                duration=duration,
                method='melspectrogram'
            )
            
            results.append(A_full)
            print(f"✓ {audio_path}: 形状 {A_full.shape}")
            
        except FileNotFoundError:
            print(f"✗ {audio_path}: 文件未找到")
        except Exception as e:
            print(f"✗ {audio_path}: 错误 - {e}")
    
    if results:
        # 可以转换为batch格式
        batch_features = np.stack(results, axis=0)
        print(f"\n  批量特征形状: {batch_features.shape}")  # (batch_size, L, d_a)
        print(f"  批次大小: {batch_features.shape[0]}")
        print(f"  帧数: {batch_features.shape[1]}")
        print(f"  特征维度: {batch_features.shape[2]}")


def example_with_audio_array():
    """使用音频数组的示例"""
    print("\n" + "=" * 60)
    print("示例6: 使用已加载的音频数组")
    print("=" * 60)
    
    import librosa
    
    audio_path = "your_audio.wav"
    
    try:
        # 先加载音频
        audio, sr = librosa.load(audio_path, sr=22050)
        print(f"✓ 音频加载成功")
        print(f"  音频长度: {len(audio)} 采样点")
        print(f"  采样率: {sr} Hz")
        print(f"  时长: {len(audio) / sr:.2f} 秒")
        
        # 使用音频数组提取特征
        extractor = AudioFeatureExtractor(feature_dim=128)
        A_full = extractor.extract_features(audio_array=audio)
        
        print(f"\n✓ 特征提取成功")
        print(f"  特征形状: {A_full.shape}")
        print(f"  帧数: {A_full.shape[0]}")
        print(f"  预期帧数: {int(len(audio) / sr * 12)}")
        
    except FileNotFoundError:
        print(f"✗ 音频文件未找到: {audio_path}")


def example_time_alignment_verification():
    """时间对齐验证示例"""
    print("\n" + "=" * 60)
    print("示例7: 时间对齐验证")
    print("=" * 60)
    
    duration = 5.0  # 5秒
    target_frames = int(duration * 12)  # 60帧
    
    print(f"目标时长: {duration} 秒")
    print(f"目标帧数: {target_frames} 帧")
    print(f"采样率: 12Hz (1秒12个向量)")
    print(f"\n时间对齐表:")
    print(f"{'帧索引':<10} {'时间点(秒)':<15} {'对应动作帧':<15}")
    print("-" * 40)
    
    for i in range(0, target_frames + 1, 6):  # 每0.5秒显示一次
        time_point = i / 12
        print(f"{i:<10} {time_point:<15.2f} {i:<15}")
    
    print(f"\n对齐规则验证:")
    print(f"  ✓ A_full[i] 对应时间点 i/12 秒")
    print(f"  ✓ 从第0秒开始 (A_full[0] = 0.00秒)")
    print(f"  ✓ 每帧间隔 1/12 ≈ 0.0833 秒")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("音频特征提取 - 使用示例")
    print("=" * 60)
    
    # 运行示例
    example_basic_usage()
    example_fixed_duration()
    example_different_dimensions()
    example_different_methods()
    example_batch_processing()
    example_with_audio_array()
    example_time_alignment_verification()
    
    print("\n" + "=" * 60)
    print("所有示例完成！")
    print("=" * 60)

