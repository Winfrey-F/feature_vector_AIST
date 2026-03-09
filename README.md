# 音频特征提取工具 - MP3格式

## 功能说明

本工具用于提取MP3音频特征向量，输出格式为 `A_full`，形状 `(L, d_a)`：

- **L** = 动作帧数（12Hz采样率，持续S秒则L≈12S）
- **d_a** = 固定特征维度（64或128）
- **采样率**: 12Hz（1秒12个向量）
- **起始时间**: 从第0秒开始
- **对齐规则**: `A_full[i]` 对应动作第 i 帧的音频（时间点 `i/12` 秒）

## 安装依赖

```bash
pip install numpy librosa soundfile
```

**注意**: 需要安装 `soundfile` 来支持MP3格式。

## 快速开始

### JSON输出（推荐）

```python
from extract_audio_features import extract_audio_features_to_json

# 提取特征并保存为JSON文件
result = extract_audio_features_to_json(
    audio_path="audio.mp3",
    feature_dim=128,
    output_path="features.json"
)

# result 是字典格式，包含所有特征数据
```

### 获取numpy数组

```python
from extract_audio_features import extract_audio_features

# 提取MP3音频特征（128维）
A_full = extract_audio_features(
    audio_path="audio.mp3",
    feature_dim=128
)

# A_full 是 numpy 数组，形状 (L, 128)
```

### 提取固定时长的特征

```python
# 提取10秒的音频特征
A_full = extract_audio_features(
    audio_path="audio.mp3",
    feature_dim=128,
    duration=10.0  # 10秒
)
```

### 使用不同的特征维度

```python
# 64维特征
A_full_64 = extract_audio_features(
    audio_path="audio.mp3",
    feature_dim=64,
    duration=5.0
)

# 128维特征
A_full_128 = extract_audio_features(
    audio_path="audio.mp3",
    feature_dim=128,
    duration=5.0
)
```

## 时间对齐说明

### 对齐规则

- `A_full[0]` 对应时间点 `0/12 = 0.00` 秒
- `A_full[1]` 对应时间点 `1/12 = 0.08` 秒
- `A_full[12]` 对应时间点 `12/12 = 1.00` 秒
- `A_full[i]` 对应时间点 `i/12` 秒

### 示例

对于5秒的音频：
- 帧数 L = 5 × 12 = 60
- `A_full[0]` → 0.00秒
- `A_full[30]` → 2.50秒
- `A_full[59]` → 4.92秒

## 输出格式

### JSON格式（推荐）

使用 `extract_audio_features_to_json()` 函数输出JSON格式：

```json
{
  "shape": [120, 128],
  "L": 120,
  "d_a": 128,
  "duration": 10.0,
  "fps": 12,
  "features": [[...], [...], ...]
}
```

**说明**: 
- `A_full[i]` 对应动作第 i 帧的音频（时间点 `i/12` 秒）
- 从第0秒开始，每帧间隔 `1/12` 秒
- 示例：`A_full[0]` → 0.00秒，`A_full[12]` → 1.00秒，`A_full[60]` → 5.00秒

### Numpy数组格式

使用 `extract_audio_features()` 函数返回numpy数组：

- **类型**: `numpy.ndarray`
- **形状**: `(L, d_a)`
  - `L`: 帧数 = 音频时长(秒) × 12
  - `d_a`: 特征维度（64或128）
- **数据类型**: `float32`

### 示例输出

```python
# 5秒音频，128维特征
A_full.shape  # (60, 128)

# 10秒音频，64维特征
A_full.shape  # (120, 64)
```

## 注意事项

1. **格式**: 仅支持MP3格式
2. **采样率**: 默认音频采样率为22050Hz
3. **帧率**: 固定为12Hz（1秒12个向量）
4. **时间对齐**: 从第0秒开始，每帧间隔1/12秒
5. **特征方法**: 使用Mel频谱图特征

## 测试

运行测试脚本，传入任意MP3文件路径即可。用法见下，无参数时退出码为 1。

```bash
# 用法
python test.py <audio.mp3> [output.json]

# 基本用法：提取指定MP3的特征，输出为 features.json
python test.py your_audio.mp3

# 指定输出文件名
python test.py your_audio.mp3 output.json

# 示例
python test.py song.mp3 my_features.json
```

测试脚本会：
- 读取你指定的MP3文件
- 提取128维特征（可通过修改 test.py 中的 feature_dim 参数调整）
- 输出为JSON文件（默认 `features.json`，可通过第二个参数指定）

## 文件说明

- `extract_audio_features.py`: 主要功能实现
- `test.py`: 测试脚本
- `README.md`: 本文档
