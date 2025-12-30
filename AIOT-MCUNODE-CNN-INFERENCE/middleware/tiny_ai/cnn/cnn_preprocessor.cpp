/**
 * @file cnn_preprocessor.cpp
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief CNN Preprocessor - Signal preprocessing implementation
 * @version 1.0
 * @date 2025-12-29
 * @copyright Copyright (c) 2025
 */

#include "cnn_preprocessor.h"
#include "tiny_fft.h"
#include "tiny_resample.h"
#include <math.h>
#include <string.h>
#include <stdbool.h>
#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#include "esp_log.h"
static const char* TAG_PREPROCESSOR = "CNN_PREPROCESSOR";
#endif

#ifdef __cplusplus
extern "C"
{
#endif

// Internal helper functions
static tiny_error_t process_frequency_domain(const float* input,
                                             int input_length,
                                             float* output,
                                             int output_length);
static tiny_error_t process_time_domain(const float* input,
                                         int input_length,
                                         float* output,
                                         int output_length);

tiny_error_t cnn_preprocessor_preprocess(const float* input,
                                          int input_length,
                                          float* output,
                                          int output_length)
{
    // Parameter validation
    if (input == NULL || output == NULL)
    {
        return TINY_ERR_DSP_NULL_POINTER;
    }

    if (input_length <= 0 || output_length <= 0)
    {
        return TINY_ERR_DSP_INVALID_PARAM;
    }

    // Split output: half for frequency domain, half for time domain
    int freq_output_len = output_length / 2;
    int time_output_len = output_length - freq_output_len;

    // Temporary buffers
    float freq_output[CNN_INPUT_LENGTH / 2];
    float time_output[CNN_INPUT_LENGTH / 2];

    // Process frequency domain
    tiny_error_t ret = process_frequency_domain(input, input_length, 
                                                 freq_output, freq_output_len);
    if (ret != TINY_OK)
    {
        return ret;
    }

    // Process time domain
    ret = process_time_domain(input, input_length, time_output, time_output_len);
    if (ret != TINY_OK)
    {
        return ret;
    }

    // Combine: time domain first, then frequency domain
    memcpy(output, time_output, time_output_len * sizeof(float));
    memcpy(output + time_output_len, freq_output, freq_output_len * sizeof(float));

    return TINY_OK;
}

static tiny_error_t process_frequency_domain(const float* input,
                                             int input_length,
                                             float* output,
                                             int output_length)
{
    // FFT requires power-of-2 length, so we pad to next power of 2
    // Find next power of 2 >= input_length
    int fft_size = 1;
    while (fft_size < input_length)
    {
        fft_size <<= 1;  // fft_size *= 2
    }
    // For 3000, fft_size = 4096
    int n_positive = fft_size / 2 + 1;  // Positive frequencies: fft_size/2 + 1
    
#ifdef ESP_PLATFORM
    // Debug: Print preprocessing step info
    ESP_LOGI(TAG_PREPROCESSOR, "Frequency domain processing: input_len=%d, fft_size=%d, n_positive=%d, output_len=%d",
             input_length, fft_size, n_positive, output_length);
#endif

    // Temporary buffers - Use heap allocation to avoid stack overflow
    float* padded_input = NULL;
    float* fft_result = NULL;
    float* power_spectrum = NULL;
    float* power_positive = NULL;
    float* power_db = NULL;
    float* power_normalized = NULL;

#ifdef ESP_PLATFORM
    // Allocate from PSRAM
    padded_input = (float*)heap_caps_malloc(fft_size * sizeof(float), MALLOC_CAP_SPIRAM);
    fft_result = (float*)heap_caps_malloc(fft_size * 2 * sizeof(float), MALLOC_CAP_SPIRAM);
    power_spectrum = (float*)heap_caps_malloc(fft_size * sizeof(float), MALLOC_CAP_SPIRAM);
    power_positive = (float*)heap_caps_malloc(n_positive * sizeof(float), MALLOC_CAP_SPIRAM);
    power_db = (float*)heap_caps_malloc(n_positive * sizeof(float), MALLOC_CAP_SPIRAM);
    power_normalized = (float*)heap_caps_malloc(n_positive * sizeof(float), MALLOC_CAP_SPIRAM);
    
    // Fallback to internal RAM if PSRAM fails
    if (padded_input == NULL) padded_input = (float*)malloc(fft_size * sizeof(float));
    if (fft_result == NULL) fft_result = (float*)malloc(fft_size * 2 * sizeof(float));
    if (power_spectrum == NULL) power_spectrum = (float*)malloc(fft_size * sizeof(float));
    if (power_positive == NULL) power_positive = (float*)malloc(n_positive * sizeof(float));
    if (power_db == NULL) power_db = (float*)malloc(n_positive * sizeof(float));
    if (power_normalized == NULL) power_normalized = (float*)malloc(n_positive * sizeof(float));
#else
    padded_input = (float*)malloc(fft_size * sizeof(float));
    fft_result = (float*)malloc(fft_size * 2 * sizeof(float));
    power_spectrum = (float*)malloc(fft_size * sizeof(float));
    power_positive = (float*)malloc(n_positive * sizeof(float));
    power_db = (float*)malloc(n_positive * sizeof(float));
    power_normalized = (float*)malloc(n_positive * sizeof(float));
#endif

    // Check allocation
    if (padded_input == NULL || fft_result == NULL || power_spectrum == NULL ||
        power_positive == NULL || power_db == NULL || power_normalized == NULL)
    {
        // Free any allocated memory
#ifdef ESP_PLATFORM
        if (padded_input) heap_caps_free(padded_input);
        if (fft_result) heap_caps_free(fft_result);
        if (power_spectrum) heap_caps_free(power_spectrum);
        if (power_positive) heap_caps_free(power_positive);
        if (power_db) heap_caps_free(power_db);
        if (power_normalized) heap_caps_free(power_normalized);
#else
        if (padded_input) free(padded_input);
        if (fft_result) free(fft_result);
        if (power_spectrum) free(power_spectrum);
        if (power_positive) free(power_positive);
        if (power_db) free(power_db);
        if (power_normalized) free(power_normalized);
#endif
        return TINY_ERR_DSP_MEMORY_ALLOC;
    }

    // 1. Pad input to fft_size with zeros
    memcpy(padded_input, input, input_length * sizeof(float));
    memset(padded_input + input_length, 0, (fft_size - input_length) * sizeof(float));

    // 2. Initialize FFT (if not already initialized)
    // Note: FFT should be initialized once at startup (in test_step1_init)
    // We don't initialize here to avoid reinitialization error
    // If FFT is not initialized, tiny_fft_f32 will return TINY_ERR_DSP_UNINITIALIZED

    // 3. Compute FFT (no window for now, matching prenn.py)
#ifdef ESP_PLATFORM
    ESP_LOGI(TAG_PREPROCESSOR, "Calling tiny_fft_f32: fft_size=%d", fft_size);
#endif
    tiny_error_t ret = tiny_fft_f32(padded_input, fft_size, fft_result, TINY_FFT_WINDOW_NONE);
    if (ret != TINY_OK)
    {
#ifdef ESP_PLATFORM
        ESP_LOGE(TAG_PREPROCESSOR, "tiny_fft_f32 failed: error=%d (0x%X)", ret, ret);
#endif
        // Free memory before returning
#ifdef ESP_PLATFORM
        heap_caps_free(padded_input);
        heap_caps_free(fft_result);
        heap_caps_free(power_spectrum);
        heap_caps_free(power_positive);
        heap_caps_free(power_db);
        heap_caps_free(power_normalized);
#else
        free(padded_input);
        free(fft_result);
        free(power_spectrum);
        free(power_positive);
        free(power_db);
        free(power_normalized);
#endif
        return ret;
    }
#ifdef ESP_PLATFORM
    ESP_LOGI(TAG_PREPROCESSOR, "FFT computation successful");
#endif

    // 4. Calculate power spectrum: |FFT|^2
    // Use tiny_fft_power_spectrum_f32 if available, otherwise compute manually
    ret = tiny_fft_power_spectrum_f32(fft_result, fft_size, power_spectrum);
    if (ret != TINY_OK)
    {
        // Fallback: manual calculation
        for (int i = 0; i < fft_size; i++)
        {
            float re = fft_result[i * 2];
            float im = fft_result[i * 2 + 1];
            power_spectrum[i] = re * re + im * im;
        }
    }

    // 5. Take only positive frequencies (first half + DC)
    // n_positive already calculated above
    for (int i = 0; i < n_positive; i++)
    {
        power_positive[i] = power_spectrum[i];
    }

    // 6. Convert to dB: 10*log10(psd + eps)
    for (int i = 0; i < n_positive; i++)
    {
        power_db[i] = 10.0f * log10f(power_positive[i] + CNN_EPS);
    }

    // 7. Normalize: (psd - mean) / std
    // Calculate mean
    float mean = 0.0f;
    for (int i = 0; i < n_positive; i++)
    {
        mean += power_db[i];
    }
    mean /= n_positive;

    // Calculate std
    float variance = 0.0f;
    for (int i = 0; i < n_positive; i++)
    {
        float diff = power_db[i] - mean;
        variance += diff * diff;
    }
    float std = sqrtf(variance / n_positive + CNN_EPS);

    // Normalize
    for (int i = 0; i < n_positive; i++)
    {
        power_normalized[i] = (power_db[i] - mean) / std;
        // Replace NaN with 0
        if (power_normalized[i] != power_normalized[i])  // NaN check
        {
            power_normalized[i] = 0.0f;
        }
    }

    // 8. Resample to output_length
#ifdef ESP_PLATFORM
    ESP_LOGI(TAG_PREPROCESSOR, "Resampling: n_positive=%d -> output_len=%d", n_positive, output_length);
#endif
    ret = tiny_resample_f32(power_normalized, n_positive, output, output_length);
    
    // Free allocated memory
#ifdef ESP_PLATFORM
    heap_caps_free(padded_input);
    heap_caps_free(fft_result);
    heap_caps_free(power_spectrum);
    heap_caps_free(power_positive);
    heap_caps_free(power_db);
    heap_caps_free(power_normalized);
#else
    free(padded_input);
    free(fft_result);
    free(power_spectrum);
    free(power_positive);
    free(power_db);
    free(power_normalized);
#endif

    if (ret != TINY_OK)
    {
#ifdef ESP_PLATFORM
        ESP_LOGE(TAG_PREPROCESSOR, "tiny_resample_f32 failed: error=%d (0x%X)", ret, ret);
#endif
        return ret;
    }

#ifdef ESP_PLATFORM
    ESP_LOGI(TAG_PREPROCESSOR, "Frequency domain processing complete");
#endif
    return TINY_OK;
}

static tiny_error_t process_time_domain(const float* input,
                                         int input_length,
                                         float* output,
                                         int output_length)
{
    // 1. Calculate decimation factor (matching prenn.py: max(1, int(input_length / len_ts)))
    int decimation_factor = input_length / output_length;  // Floor division
    if (decimation_factor < 1)
    {
        decimation_factor = 1;
    }

    // 2. Decimation: simple downsampling by taking every Nth point
    float* decimated = NULL;
    int decimated_len = 0;
    int max_decimated_len = (input_length > CNN_INPUT_LENGTH / 2) ? input_length : CNN_INPUT_LENGTH / 2;
    
#ifdef ESP_PLATFORM
    decimated = (float*)heap_caps_malloc(max_decimated_len * sizeof(float), MALLOC_CAP_SPIRAM);
    if (decimated == NULL)
    {
        decimated = (float*)malloc(max_decimated_len * sizeof(float));
    }
#else
    decimated = (float*)malloc(max_decimated_len * sizeof(float));
#endif

    if (decimated == NULL)
    {
        return TINY_ERR_DSP_MEMORY_ALLOC;
    }
    
    if (decimation_factor > 1)
    {
        // Use tiny_downsample_skip_f32: keep=1, skip=decimation_factor
        tiny_error_t ret = tiny_downsample_skip_f32(input, input_length, 
                                                     decimated, &decimated_len, 
                                                     1, decimation_factor);
        if (ret != TINY_OK)
        {
#ifdef ESP_PLATFORM
            heap_caps_free(decimated);
#else
            free(decimated);
#endif
            return ret;
        }
    }
    else
    {
        // No decimation needed, just copy
        memcpy(decimated, input, input_length * sizeof(float));
        decimated_len = input_length;
    }

    // 3. Normalize: (ts - mean) / std
    // Calculate mean
    float mean = 0.0f;
    for (int i = 0; i < decimated_len; i++)
    {
        mean += decimated[i];
    }
    mean /= decimated_len;

    // Calculate std
    float variance = 0.0f;
    for (int i = 0; i < decimated_len; i++)
    {
        float diff = decimated[i] - mean;
        variance += diff * diff;
    }
    float std = sqrtf(variance / decimated_len + CNN_EPS);

    // Normalize - use decimated buffer for normalized data (overwrite)
    for (int i = 0; i < decimated_len; i++)
    {
        decimated[i] = (decimated[i] - mean) / std;
        // Replace NaN with 0
        if (decimated[i] != decimated[i])  // NaN check
        {
            decimated[i] = 0.0f;
        }
    }

    // 4. Resample to exact output_length if needed
    tiny_error_t ret = TINY_OK;
    if (decimated_len != output_length)
    {
        ret = tiny_resample_f32(decimated, decimated_len, output, output_length);
        if (ret != TINY_OK)
        {
            // Free memory before returning
#ifdef ESP_PLATFORM
            heap_caps_free(decimated);
#else
            free(decimated);
#endif
            return ret;
        }
    }
    else
    {
        memcpy(output, decimated, output_length * sizeof(float));
    }

    // Free allocated memory
#ifdef ESP_PLATFORM
    heap_caps_free(decimated);
#else
    free(decimated);
#endif

    return ret;
}

#ifdef __cplusplus
}
#endif

