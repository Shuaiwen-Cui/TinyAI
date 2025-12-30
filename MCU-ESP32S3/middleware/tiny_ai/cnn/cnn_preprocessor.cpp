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

    // Temporary buffers
    float padded_input[4096];  // Max FFT size
    float fft_result[4096 * 2];  // Complex: [Re0, Im0, Re1, Im1, ...]
    float power_spectrum[4096];
    float power_positive[2049];  // Positive frequencies: fft_size/2 + 1
    float power_db[2049];
    float power_normalized[2049];

    // 1. Pad input to fft_size with zeros
    memcpy(padded_input, input, input_length * sizeof(float));
    memset(padded_input + input_length, 0, (fft_size - input_length) * sizeof(float));

    // 2. Initialize FFT (if not already initialized)
    // Note: This should be called once at startup, but we check here for safety
    static bool fft_initialized = false;
    if (!fft_initialized)
    {
        tiny_error_t ret = tiny_fft_init(fft_size);
        if (ret != TINY_OK)
        {
            return ret;
        }
        fft_initialized = true;
    }

    // 3. Compute FFT (no window for now, matching prenn.py)
    tiny_error_t ret = tiny_fft_f32(padded_input, fft_size, fft_result, TINY_FFT_WINDOW_NONE);
    if (ret != TINY_OK)
    {
        return ret;
    }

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
    int n_positive = fft_size / 2 + 1;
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
    ret = tiny_resample_f32(power_normalized, n_positive, output, output_length);
    if (ret != TINY_OK)
    {
        return ret;
    }

    return TINY_OK;
}

static tiny_error_t process_time_domain(const float* input,
                                         int input_length,
                                         float* output,
                                         int output_length)
{
    // 1. Calculate decimation factor
    int decimation_factor = (input_length + output_length - 1) / output_length;  // Ceiling division
    if (decimation_factor < 1)
    {
        decimation_factor = 1;
    }

    // 2. Decimation: simple downsampling by taking every Nth point
    float decimated[CNN_INPUT_LENGTH / 2];
    int decimated_len = 0;
    
    if (decimation_factor > 1)
    {
        // Use tiny_downsample_skip_f32: keep=1, skip=decimation_factor
        tiny_error_t ret = tiny_downsample_skip_f32(input, input_length, 
                                                     decimated, &decimated_len, 
                                                     1, decimation_factor);
        if (ret != TINY_OK)
        {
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

    // Normalize
    float normalized[CNN_INPUT_LENGTH / 2];
    for (int i = 0; i < decimated_len; i++)
    {
        normalized[i] = (decimated[i] - mean) / std;
        // Replace NaN with 0
        if (normalized[i] != normalized[i])  // NaN check
        {
            normalized[i] = 0.0f;
        }
    }

    // 4. Resample to exact output_length if needed
    if (decimated_len != output_length)
    {
        tiny_error_t ret = tiny_resample_f32(normalized, decimated_len, output, output_length);
        if (ret != TINY_OK)
        {
            return ret;
        }
    }
    else
    {
        memcpy(output, normalized, output_length * sizeof(float));
    }

    return TINY_OK;
}

#ifdef __cplusplus
}
#endif

