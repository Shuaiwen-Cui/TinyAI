# TinyAI 模块实现计划

## 项目概述
在 `MCU-ESP32S3/middleware/tiny_ai` 中实现完整的AI推理流程：
1. 从SD卡读取CSV数据
2. 数据预处理（类似 `prenn.py`）
3. CNN模型推理（基于训练的 `cnn_model_pytorch.onnx`）

## 模型架构
```
Input: (1, 128, 1)  # (batch, sequence_length, features)
  ↓
Transpose: (1, 1, 128)  # Conv1D expects (batch, channels, length)
  ↓
Conv1D: in_channels=1, out_channels=4, kernel_size=3, padding=1
  ↓
BatchNorm1d: 4 channels
  ↓
ReLU
  ↓
AdaptiveAvgPool1d: output_size=1  # (1, 4, 1)
  ↓
Squeeze: (1, 4)
  ↓
Linear: in_features=4, out_features=3
  ↓
Output: (1, 3)  # Logits for 3 classes
```

## 预处理流程 (prenn.py)
```
Input: (3000,)  # 单个DOF，3000个时间点
  ↓
频域处理:
  - FFT: (3000,) -> (3000,) complex
  - 功率谱: |FFT|^2 -> (1501,)  # 只取正频率
  - dB转换: 10*log10(psd + eps)
  - 归一化: (psd - mean) / std
  - 重采样: (1501,) -> (64,)
  ↓
时域处理:
  - Decimation: (3000,) -> (~64,)  # 直接降采样
  - 归一化: (ts - mean) / std
  - 重采样: (~64,) -> (64,)  # 确保精确长度
  ↓
合并: (64,) + (64,) -> (128,)
  ↓
输出: (128,)  # 单个通道128维特征
```

## 文件结构设计

```
tiny_ai/
├── include/
│   ├── tiny_ai.h              # 主接口（统合所有AI功能，供主程序调用）
│   └── tiny_ai_config.h       # 通用配置（CNN相关配置放在这里）
├── cnn/                       # CNN实现（作为tiny_ai的一个案例）
│   ├── cnn_data_loader.h      # CSV数据读取头文件
│   ├── cnn_data_loader.cpp    # CSV读取实现
│   ├── cnn_preprocessor.h     # 预处理模块头文件
│   ├── cnn_preprocessor.cpp   # 预处理实现
│   ├── cnn_model_params.h     # 模型参数（常量）
│   ├── cnn_model_params.cpp   # 模型参数定义
│   ├── cnn_inference.h        # CNN推理模块头文件
│   ├── cnn_inference.cpp      # CNN推理实现
│   └── CMakeLists.txt         # CNN子模块构建配置
└── CMakeLists.txt             # 主构建配置
```

**架构说明：**
- `include/tiny_ai.h`: 统合接口，声明所有对外功能函数（C接口）
- `include/tiny_ai_config.h`: 通用配置，包含CNN相关配置参数
- `cnn/`: CNN具体实现，作为tiny_ai的一个案例
- 所有实现文件包含 `tiny_ai_config.h` 获取配置
- 最终功能函数在 `tiny_ai.h` 中声明，供主程序调用

## 实现步骤

### Step 1: 创建模块化文件结构
- [ ] 创建 `cnn/` 目录结构
- [ ] 创建所有头文件和源文件框架
- [ ] 在 `tiny_ai_config.h` 中添加CNN相关配置
- [ ] 定义基本数据结构和错误码
- [ ] 设置模块间依赖关系

### Step 2: CSV数据读取模块 (`cnn_data_loader`)
**功能：**
- 从SD卡读取CSV文件
- 跳过表头（第一行）
- 解析第二行数据（1行，3000个值）- **单个DOF的单次数据**
- 支持文件路径构建（如 `/sdcard/EQ-00001.csv`）

**文件：** `cnn/cnn_data_loader.h`, `cnn/cnn_data_loader.cpp`

**接口：**
```cpp
// 内部实现类（不对外暴露）
class CNNDataLoader {
public:
    // 读取CSV文件，跳过表头，读取第二行数据
    // 输入：filepath - CSV文件路径
    // 输出：output - 数据数组（3000个float值）
    //       num_samples - 采样点数（应为3000）
    static tiny_error_t load_csv(const char* filepath, 
                                  float* output, 
                                  int* num_samples);
    
    // 构建文件路径
    // 例如：build_filepath("EQ", 1, path, max_len) -> "/sdcard/EQ-00001.csv"
    static void build_filepath(const char* type, int index, char* filepath, size_t max_len);
};
```

### Step 3: 预处理模块 (`cnn_preprocessor`)
**功能：**
- FFT计算（使用 `tiny_fft`）
- 功率谱计算
- dB转换
- 归一化（Z-score）
- 重采样（使用 `tiny_resample`）
- Decimation（使用 `tiny_downsample_skip`）

**文件：** `cnn/cnn_preprocessor.h`, `cnn/cnn_preprocessor.cpp`

**接口：**
```cpp
// 内部实现类（不对外暴露）
class CNNPreprocessor {
public:
    // 预处理函数（类似prenn.py）
    // 输入：input - 原始信号 (input_length个值，单个DOF)
    //       input_length - 输入长度（通常为3000）
    // 输出：output - 预处理后的特征 (output_length个值，通常为128)
    //       output_length - 输出长度（默认128）
    static tiny_error_t preprocess(const float* input,      // (input_length,)
                                   int input_length,        // 通常为3000
                                   float* output,           // (output_length=128,)
                                   int output_length = 128);
    
private:
    // 频域处理：FFT -> 功率谱 -> dB -> 归一化 -> 重采样
    static tiny_error_t process_frequency_domain(const float* input,
                                                  int input_length,
                                                  float* output,
                                                  int output_length);
    
    // 时域处理：Decimation -> 归一化 -> 重采样
    static tiny_error_t process_time_domain(const float* input,
                                             int input_length,
                                             float* output,
                                             int output_length);
};
```

### Step 4: 模型参数 (`cnn_model_params`)
**功能：**
- 从训练好的模型提取参数
- 定义为C++常量数组
- 包含所有层参数：Conv1D, BatchNorm, Linear

**文件：** `cnn/cnn_model_params.h`, `cnn/cnn_model_params.cpp`

**内容：**
```cpp
// Conv1D参数
extern const float CNN_CONV1_WEIGHT[4][1][3];
extern const float CNN_CONV1_BIAS[4];

// BatchNorm参数
extern const float CNN_BN1_WEIGHT[4];
extern const float CNN_BN1_BIAS[4];
extern const float CNN_BN1_MEAN[4];
extern const float CNN_BN1_VAR[4];

// Linear参数
extern const float CNN_FC_WEIGHT[3][4];
extern const float CNN_FC_BIAS[3];
```

### Step 5: CNN推理模块 (`cnn_inference`)
**功能：**
- Conv1D层实现
- BatchNorm1d层实现
- ReLU激活
- GlobalAveragePooling1d实现
- Linear层实现
- 完整前向传播

**文件：** `cnn/cnn_inference.h`, `cnn/cnn_inference.cpp`

**接口：**
```cpp
// 内部实现类（不对外暴露）
class CNNInference {
public:
    // 推理函数
    static tiny_error_t forward(const float* input,  // (1, 128, 1)
                                float* output,       // (1, 3)
                                int input_length = 128);
    
private:
    // 各层实现
    static void conv1d(...);
    static void batchnorm1d(...);
    static void relu(...);
    static void global_avg_pool1d(...);
    static void linear(...);
};
```

### Step 6: 统一接口声明 (`tiny_ai.h`)
**功能：**
- 在 `include/tiny_ai.h` 中声明对外接口函数
- 提供C接口（C++兼容）
- 供主程序调用

**文件：** `include/tiny_ai.h`（修改现有文件）

**接口声明：**
```c
#ifdef __cplusplus
extern "C"
{
#endif

/**
 * @brief CNN推理：从CSV文件读取数据并进行推理
 * @param filepath CSV文件路径（如 "/sdcard/EQ-00001.csv"）
 * @param output_probs 输出概率数组 [3] (Earthquake, Impact, Strong Wind)
 * @param predicted_class 预测类别 (0=Earthquake, 1=Impact, 2=Strong Wind)
 * @return tiny_error_t
 */
tiny_error_t tiny_ai_cnn_infer_from_csv(const char* filepath, 
                                         float* output_probs,  // (3,)
                                         int* predicted_class);

/**
 * @brief CNN推理：从原始数据直接推理
 * @param raw_data 原始数据数组 (3000 samples，单个DOF)
 * @param num_samples 采样点数（通常为3000）
 * @param output_probs 输出概率数组 [3]
 * @param predicted_class 预测类别
 * @return tiny_error_t
 */
tiny_error_t tiny_ai_cnn_infer_from_data(const float* raw_data,  // (3000,)
                                          int num_samples,        // 通常为3000
                                          float* output_probs,    // (3,)
                                          int* predicted_class);

#ifdef __cplusplus
}
#endif
```

**实现位置：** `cnn/cnn_inference.cpp` 中实现这些函数，内部调用各个模块

### Step 7: 更新配置和构建系统
- [ ] 在 `tiny_ai_config.h` 中添加CNN相关配置（输入输出尺寸、文件路径等）
- [ ] 更新 `cnn/CMakeLists.txt` 添加所有源文件
- [ ] 更新主 `CMakeLists.txt` 包含cnn子模块
- [ ] 确保依赖关系（tiny_dsp, tiny_math, node_sdcard）

## 技术细节

### 数据流
```
SD卡CSV文件（每个文件：1个DOF，3000个时间点）
  ↓ [DataLoader]
原始数据 (1, 3000)  # 单个DOF的单次数据
  ↓ [Preprocessor]
预处理数据 (1, 128)  # 单个通道预处理后
  ↓ [Reshape]
模型输入 (1, 128, 1)  # (batch=1, sequence=128, features=1)
  ↓ [CNNInference]
输出概率 (1, 3)  # (batch=1, classes=3)
  ↓ [argmax]
预测类别 (0/1/2)  # Earthquake, Impact, Strong Wind
```

**重要说明：**
- 每个CSV文件只包含**一个自由度（DOF）**的单次数据
- CSV格式：第1行是表头（t_0, t_1, ..., t_2999），第2行是数据（3000个值）
- 预处理针对单个通道进行，输出128维特征
- 模型输入形状：(1, 128, 1) - 单个样本，128个时间步，1个特征

### 内存管理
- 使用静态缓冲区避免动态分配
- 定义最大缓冲区大小
- 考虑ESP32内存限制（512KB SRAM）

### 数值精度
- 使用 `float` 类型（32位浮点）
- 注意归一化时的数值稳定性
- 处理NaN和Inf值

### 性能优化
- 利用ESP32 DSP库加速FFT
- 使用定点运算可能（如果精度允许）
- 减少不必要的内存拷贝

## 依赖关系
- `tiny_dsp`: FFT, 重采样
- `tiny_math`: 矩阵运算（如果需要）
- `node_sdcard`: SD卡文件系统
- ESP32标准库: `stdio.h`, `string.h`, `math.h`

## 配置参数 (`tiny_ai_config.h`)

需要在 `include/tiny_ai_config.h` 中添加的CNN相关配置：

```c
// CNN模型配置
#define CNN_INPUT_LENGTH 128           // 模型输入长度（预处理后）
#define CNN_OUTPUT_CLASSES 3           // 输出类别数
#define CNN_RAW_INPUT_SAMPLES 3000     // 原始输入采样点数（单个DOF）

// CSV文件配置
#define CNN_CSV_MAX_PATH_LEN 128       // 最大文件路径长度
#define CNN_CSV_MAX_LINE_LEN 20000     // CSV最大行长度
#define CNN_CSV_DATA_START_LINE 2      // 数据开始行（跳过表头）

// SD卡路径配置
#define CNN_SD_MOUNT_POINT "/sdcard"   // SD卡挂载点
#define CNN_DATA_DIR_EQ "EQ"           // 地震数据目录
#define CNN_DATA_DIR_IP "IP"           // 冲击数据目录
#define CNN_DATA_DIR_SW "SW"           // 强风数据目录

// 内存缓冲区大小
#define CNN_MAX_BUFFER_SIZE 15000      // 最大缓冲区大小（用于预处理）
```

## 测试计划
1. 单元测试：每个模块独立测试
2. 集成测试：完整流程测试
3. 验证测试：与Python版本结果对比

## 注意事项
1. **CSV文件格式**：第一行是表头（t_0, t_1, ..., t_2999），第二行是数据（3000个值）
2. **数据格式**：每个CSV文件只包含**一个自由度（DOF）**的单次数据（1行，3000个时间点）
3. **文件路径**：`/sdcard/{TYPE}-{INDEX:05d}.csv`（例如：`/sdcard/EQ-00001.csv`）
4. **输入数据**：单个DOF，3000个采样点
5. **输出**：3个类别的概率（Earthquake, Impact, Strong Wind）

## 架构设计原则
1. **模块化**：CNN实现作为 `tiny_ai` 的一个案例，放在 `cnn/` 子目录
2. **配置集中**：通用配置放在 `include/tiny_ai_config.h`
3. **接口统一**：所有对外接口在 `include/tiny_ai.h` 中声明
4. **实现分离**：具体实现在 `cnn/` 目录下，不暴露内部类
5. **可扩展性**：未来可以添加其他模型（如RNN、Transformer等）作为新的子目录

