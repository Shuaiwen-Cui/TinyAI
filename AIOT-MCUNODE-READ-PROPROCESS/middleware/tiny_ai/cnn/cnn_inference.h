/**
 * @file cnn_inference.h
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief CNN Inference - Neural network forward pass
 * @version 1.0
 * @date 2025-12-29
 * @copyright Copyright (c) 2025
 *
 * @details
 * This module implements the CNN forward pass:
 * - Conv1D (1->4 channels, kernel=3, padding=1)
 * - BatchNorm1d (4 channels)
 * - ReLU
 * - GlobalAveragePooling1d
 * - Linear (4->3 classes)
 */

#pragma once

/* DEPENDENCIES */
#include "tiny_ai_config.h"
#include "cnn_model_params.h"

#ifdef __cplusplus
extern "C"
{
#endif

/**
 * @brief Perform CNN forward pass
 * 
 * @param input Input feature array (input_length features, shape: [1, input_length, 1])
 * @param output Output logits array (CNN_OUTPUT_CLASSES values)
 * @param input_length Input feature length (typically 128)
 * @return tiny_error_t TINY_OK on success, error code on failure
 */
tiny_error_t cnn_inference_forward(const float* input,
                                    float* output,
                                    int input_length);

#ifdef __cplusplus
}
#endif

