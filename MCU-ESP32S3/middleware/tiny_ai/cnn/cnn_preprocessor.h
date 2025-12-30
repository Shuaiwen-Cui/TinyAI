/**
 * @file cnn_preprocessor.h
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief CNN Preprocessor - Signal preprocessing module (similar to prenn.py)
 * @version 1.0
 * @date 2025-12-29
 * @copyright Copyright (c) 2025
 *
 * @details
 * This module implements the preprocessing pipeline:
 * - Frequency domain: FFT -> Power spectrum -> dB -> Normalize -> Resample
 * - Time domain: Decimation -> Normalize -> Resample
 * - Combine: Frequency (64) + Time (64) = 128 features
 */

#pragma once

/* DEPENDENCIES */
#include "tiny_ai_config.h"

#ifdef __cplusplus
extern "C"
{
#endif

/**
 * @brief Preprocess raw signal data
 * 
 * @param input Input signal array (input_length samples, single DOF)
 * @param input_length Input signal length (typically 3000)
 * @param output Output feature array (output_length features, typically 128)
 * @param output_length Output feature length (typically 128)
 * @return tiny_error_t TINY_OK on success, error code on failure
 */
tiny_error_t cnn_preprocessor_preprocess(const float* input,
                                          int input_length,
                                          float* output,
                                          int output_length);

#ifdef __cplusplus
}
#endif

