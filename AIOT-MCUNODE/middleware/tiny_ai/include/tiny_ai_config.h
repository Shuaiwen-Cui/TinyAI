/**
 * @file tiny_ai_config.h
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief The configuration file for the tiny_ai middleware.
 * @version 1.0
 * @date 2025-12-29
 * @copyright Copyright (c) 2025
 *
 */

#pragma once

/* DEPENDENCIES */
#include "tiny_dsp.h"
#include "tiny_error_type.h"

#ifdef __cplusplus
extern "C"
{
#endif

/* ============================================================================
 * CNN MODEL CONFIGURATION
 * ============================================================================ */

// CNN模型配置
#define CNN_INPUT_LENGTH 128           // 模型输入长度（预处理后）
#define CNN_OUTPUT_CLASSES 3           // 输出类别数
#define CNN_RAW_INPUT_SAMPLES 3000     // 原始输入采样点数（单个DOF）

// CSV文件配置
#define CNN_CSV_MAX_PATH_LEN 128       // 最大文件路径长度
#define CNN_CSV_MAX_LINE_LEN 20000     // CSV最大行长度（保留兼容性）
#define CNN_CSV_DATA_START_LINE 2      // 数据开始行（跳过表头）
#define CNN_CSV_SAMPLES_PER_LINE 100   // 每行样本数（多行格式，避免单行过长导致看门狗超时）

// SD卡路径配置
#define CNN_SD_MOUNT_POINT "/sdcard"   // SD卡挂载点
#define CNN_DATA_DIR_EQ "EQ"           // 地震数据前缀
#define CNN_DATA_DIR_IP "IP"           // 冲击数据前缀
#define CNN_DATA_DIR_SW "SW"           // 强风数据前缀
// 文件格式: /sdcard/{TYPE}-{INDEX:05d}.csv (e.g., /sdcard/EQ-00001.csv)

// 内存缓冲区大小
#define CNN_MAX_BUFFER_SIZE 15000      // 最大缓冲区大小（用于预处理）

// 数值稳定性
#define CNN_EPS 1e-12f                 // 小常数，用于避免除零和log(0)

#ifdef __cplusplus
}
#endif