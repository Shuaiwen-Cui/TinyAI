/**
 * @file tiny_ai.h
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief tiny_ai | Main header file - Unified entry point for all AI functionality
 * @version 1.0
 * @date 2025-12-29
 * @copyright Copyright (c) 2025
 *
 * @details
 * This header file provides a unified interface to all AI (Artificial Intelligence)
 * functionality in the tiny_ai middleware. It includes:
 *
 * - Usage:
 *   Simply include this header to access all AI functions:
 *   @code
 *   #include "tiny_ai.h"
 *   @endcode
 */

#pragma once

/* ============================================================================
 * DEPENDENCIES
 * ============================================================================ */

// Core configuration
#include "tiny_ai_config.h"


/* ============================================================================
 * C++ COMPATIBILITY
 * ============================================================================ */

#ifdef __cplusplus
extern "C"
{
#endif

/* ============================================================================
 * CNN INFERENCE API
 * ============================================================================ */

#include "cnn_event_classifier.hpp"

/**
 * @brief CNN推理：从CSV文件读取数据并进行推理
 * 
 * @param filepath CSV文件路径（如 "/sdcard/EQ-00001.csv"）
 * @param output_probs 输出概率数组 [3] (Earthquake, Impact, Strong Wind)
 * @param predicted_class 预测类别 (0=Earthquake, 1=Impact, 2=Strong Wind)
 * @return tiny_error_t TINY_OK on success, error code on failure
 */
tiny_error_t tiny_ai_cnn_infer_from_csv(const char* filepath, 
                                         float* output_probs,  // (3,)
                                         int* predicted_class);

/**
 * @brief CNN推理：从原始数据直接推理
 * 
 * @param raw_data 原始数据数组 (3000 samples，单个DOF)
 * @param num_samples 采样点数（通常为3000）
 * @param output_probs 输出概率数组 [3]
 * @param predicted_class 预测类别
 * @return tiny_error_t TINY_OK on success, error code on failure
 */
tiny_error_t tiny_ai_cnn_infer_from_data(const float* raw_data,  // (3000,)
                                         int num_samples,        // 通常为3000
                                         float* output_probs,    // (3,)
                                         int* predicted_class);

#ifdef __cplusplus
}
#endif
