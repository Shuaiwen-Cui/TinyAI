# CNN Event Classifier - 使用说明

## 概述

`CNNEventClassifier` 是一个测试和调试接口类，用于方便地测试CNN推理功能。

## 文件结构

- `cnn_event_classifier.hpp` - 头文件，定义类和接口
- `cnn_event_classifier.cpp` - 实现文件，包含测试函数

## 使用方法

### 1. 基本使用（在main.cpp中）

```cpp
#include "cnn_event_classifier.hpp"

extern "C" void app_main(void)
{
    // 运行所有测试
    CNNEventClassifier::test_all();
}
```

### 2. 单独使用各个功能

```cpp
#include "cnn_event_classifier.hpp"

// 初始化
CNNEventClassifier::init();

// 从CSV文件分类
int predicted_class;
float probabilities[3];
if (CNNEventClassifier::classify_from_csv("/sdcard/EQ-00001.csv", 
                                           &predicted_class, 
                                           probabilities))
{
    CNNEventClassifier::print_results(predicted_class, probabilities);
}

// 从原始数据分类
float raw_data[3000];
// ... 填充数据 ...
if (CNNEventClassifier::classify_from_data(raw_data, 
                                            &predicted_class, 
                                            probabilities))
{
    CNNEventClassifier::print_results(predicted_class, probabilities);
}

// 获取类别名称
const char* class_name = CNNEventClassifier::get_class_name(0);  // "Earthquake"

// 清理
CNNEventClassifier::deinit();
```

### 3. C接口使用

```c
#include "cnn_event_classifier.hpp"

void app_main(void)
{
    // C接口调用
    cnn_event_classifier_test_all();
}
```

## 测试流程

`test_all()` 函数会执行以下测试：

1. **初始化测试** - 初始化FFT和分类器
2. **SD卡初始化** - 初始化SD卡（如果可用）
3. **CSV文件推理测试** - 测试从SD卡读取CSV文件并进行推理
   - 测试文件：`/sdcard/EQ-00001.csv`
   - 测试文件：`/sdcard/IP-00001.csv`
   - 测试文件：`/sdcard/SW-00001.csv`
4. **原始数据推理测试** - 使用合成数据测试推理功能

## 输出示例

```
========================================
CNN Event Classifier Test Suite
========================================

[Test] Step 1: Initializing classifier...
[Test] PASSED: Initialization successful

[Test] Step 2: Initializing SD card...
[Test] PASSED: SD card initialized

[Test] Step 3: Testing CSV file inference...

[Test] Testing file: /sdcard/EQ-00001.csv
[Test] PASSED: Inference successful

========================================
CNN Classification Results:
========================================
Predicted Class: 0 (Earthquake)

Probabilities:
  Earthquake:   0.8523 (85.23%)
  Impact:       0.0821 (8.21%)
  Strong Wind:  0.0656 (6.56%)
========================================
```

## 注意事项

1. **初始化顺序**：必须先调用 `init()` 才能使用分类功能
2. **SD卡**：CSV文件测试需要SD卡已初始化，如果SD卡不可用，测试会跳过CSV部分
3. **内存**：确保ESP32有足够的内存（建议至少512KB可用SRAM）
4. **文件路径**：确保SD卡中已存在测试文件（EQ-00001.csv等）

## 调试技巧

1. **查看详细输出**：所有函数都会打印详细的调试信息
2. **检查返回值**：所有函数返回bool值，false表示失败
3. **错误码**：如果推理失败，会打印错误码，可以参考 `tiny_error_t` 定义
4. **概率值**：检查概率值是否合理（总和应该接近1.0）

