/**
 * @file cnn_inference_api.cpp
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief CNN Inference API - Unified interface implementation
 * @version 1.0
 * @date 2025-12-29
 * @copyright Copyright (c) 2025
 *
 * @details
 * This file implements the unified API functions declared in tiny_ai.h.
 * It integrates all CNN modules: data loading, preprocessing, and inference.
 */

#include "../include/tiny_ai.h"
#include "cnn_data_loader.h"
#include "cnn_preprocessor.h"
#include "cnn_inference.h"
#include <math.h>
#include <string.h>
#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#endif

#ifdef __cplusplus
extern "C"
{
#endif

// Helper function to find argmax
static int argmax(const float* array, int len)
{
    int max_idx = 0;
    float max_val = array[0];
    for (int i = 1; i < len; i++)
    {
        if (array[i] > max_val)
        {
            max_val = array[i];
            max_idx = i;
        }
    }
    return max_idx;
}

// Helper function to apply softmax (optional, for probability output)
static void softmax(const float* logits, float* probs, int len)
{
    // Find max for numerical stability
    float max_val = logits[0];
    for (int i = 1; i < len; i++)
    {
        if (logits[i] > max_val)
        {
            max_val = logits[i];
        }
    }

    // Compute exp and sum
    float sum = 0.0f;
    for (int i = 0; i < len; i++)
    {
        probs[i] = expf(logits[i] - max_val);
        sum += probs[i];
    }

    // Normalize
    if (sum > 0.0f)
    {
        for (int i = 0; i < len; i++)
        {
            probs[i] /= sum;
        }
    }
}

tiny_error_t tiny_ai_cnn_infer_from_csv(const char* filepath, 
                                         float* output_probs, 
                                         int* predicted_class)
{
    // Parameter validation
    if (filepath == NULL || output_probs == NULL || predicted_class == NULL)
    {
        return TINY_ERR_DSP_NULL_POINTER;
    }

    // Buffers - Use PSRAM for large arrays to avoid stack overflow
    float* raw_data = NULL;
    float preprocessed_data[CNN_INPUT_LENGTH];
    float logits[CNN_OUTPUT_CLASSES];

#ifdef ESP_PLATFORM
    // Allocate raw_data from PSRAM (3000 floats = 12KB)
    raw_data = (float*)heap_caps_malloc(CNN_RAW_INPUT_SAMPLES * sizeof(float), MALLOC_CAP_SPIRAM);
    if (raw_data == NULL)
    {
        // Fallback to internal RAM if PSRAM is not available
        raw_data = (float*)malloc(CNN_RAW_INPUT_SAMPLES * sizeof(float));
        if (raw_data == NULL)
        {
            return TINY_ERR_DSP_NULL_POINTER;
        }
    }
#else
    // For non-ESP platforms, use standard malloc
    raw_data = (float*)malloc(CNN_RAW_INPUT_SAMPLES * sizeof(float));
    if (raw_data == NULL)
    {
        return TINY_ERR_DSP_NULL_POINTER;
    }
#endif

    // Step 1: Load TXT data (single column format, one value per line)
    int num_samples = 0;
    tiny_error_t ret = cnn_data_loader_load_csv(filepath, raw_data, &num_samples);
    if (ret != TINY_OK)
    {
#ifdef ESP_PLATFORM
        heap_caps_free(raw_data);
#else
        free(raw_data);
#endif
        return ret;
    }

    // Step 2: Preprocess
    ret = cnn_preprocessor_preprocess(raw_data, num_samples, 
                                      preprocessed_data, CNN_INPUT_LENGTH);
    if (ret != TINY_OK)
    {
#ifdef ESP_PLATFORM
        heap_caps_free(raw_data);
#else
        free(raw_data);
#endif
        return ret;
    }

    // Step 3: CNN inference
    ret = cnn_inference_forward(preprocessed_data, logits, CNN_INPUT_LENGTH);
    if (ret != TINY_OK)
    {
#ifdef ESP_PLATFORM
        heap_caps_free(raw_data);
#else
        free(raw_data);
#endif
        return ret;
    }

    // Step 4: Apply softmax to get probabilities
    softmax(logits, output_probs, CNN_OUTPUT_CLASSES);

    // Step 5: Find predicted class
    *predicted_class = argmax(output_probs, CNN_OUTPUT_CLASSES);

    // Free allocated memory
#ifdef ESP_PLATFORM
    heap_caps_free(raw_data);
#else
    free(raw_data);
#endif

    return TINY_OK;
}

tiny_error_t tiny_ai_cnn_infer_from_data(const float* raw_data,
                                         int num_samples,
                                         float* output_probs,
                                         int* predicted_class)
{
    // Parameter validation
    if (raw_data == NULL || output_probs == NULL || predicted_class == NULL)
    {
        return TINY_ERR_DSP_NULL_POINTER;
    }

    if (num_samples != CNN_RAW_INPUT_SAMPLES)
    {
        return TINY_ERR_DSP_INVALID_LENGTH;
    }

    // Buffers
    float preprocessed_data[CNN_INPUT_LENGTH];
    float logits[CNN_OUTPUT_CLASSES];

    // Step 1: Preprocess
    tiny_error_t ret = cnn_preprocessor_preprocess(raw_data, num_samples, 
                                                    preprocessed_data, CNN_INPUT_LENGTH);
    if (ret != TINY_OK)
    {
        return ret;
    }

    // Step 2: CNN inference
    ret = cnn_inference_forward(preprocessed_data, logits, CNN_INPUT_LENGTH);
    if (ret != TINY_OK)
    {
        return ret;
    }

    // Step 3: Apply softmax to get probabilities
    softmax(logits, output_probs, CNN_OUTPUT_CLASSES);

    // Step 4: Find predicted class
    *predicted_class = argmax(output_probs, CNN_OUTPUT_CLASSES);

    return TINY_OK;
}

#ifdef __cplusplus
}
#endif

