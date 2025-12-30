/**
 * @file cnn_event_classifier.cpp
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief CNN Event Classifier - Test and Debug Implementation
 * @version 1.0
 * @date 2025-12-29
 * @copyright Copyright (c) 2025
 */

#include "cnn_event_classifier.hpp"
#include "tiny_fft.h"
#include "cnn_preprocessor.h"
#include "cnn_inference.h"
#include "tiny_view.h"
#include "tiny_time.h"
#include <string.h>
#include <math.h>
#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_task_wdt.h"
#endif

// SD card functions (if available)
#ifdef ESP_PLATFORM
#include "esp_err.h"
#include "esp_log.h"
#include <sys/stat.h>
#include <unistd.h>

// Forward declarations for SD card functions
// These should be provided by node_sdcard component
// The header will be found via CMakeLists.txt dependencies
extern "C" {
    esp_err_t sd_card_init(void);
}
#else
// Non-ESP32 platform: define dummy functions
#define ESP_OK 0
#define ESP_FAIL -1
typedef int esp_err_t;
static esp_err_t sd_card_init(void) { return ESP_OK; }
#endif

#ifdef __cplusplus

bool CNNEventClassifier::s_initialized = false;

bool CNNEventClassifier::init()
{
    if (s_initialized)
    {
        printf("[CNN] Already initialized, skipping\n");
        return true;
    }

    // Initialize FFT (required for preprocessing)
    // Use 4096 as FFT size (next power of 2 >= 3000)
    printf("[CNN] Initializing FFT (size: 4096)...\n");
    tiny_error_t ret = tiny_fft_init(4096);
    if (ret != TINY_OK)
    {
        if (ret == TINY_ERR_DSP_REINITIALIZED)
        {
            printf("[CNN] Warning: FFT already initialized (this is OK)\n");
            // FFT is already initialized, continue
        }
        else
        {
            printf("[CNN] Failed to initialize FFT: %d (0x%X)\n", ret, ret);
            return false;
        }
    }
    else
    {
        printf("[CNN] FFT initialized successfully\n");
    }

    s_initialized = true;
    return true;
}

void CNNEventClassifier::deinit()
{
    if (!s_initialized)
    {
        return;
    }

    tiny_fft_deinit();
    s_initialized = false;
    printf("[CNN] Deinitialized\n");
}

bool CNNEventClassifier::classify_from_csv(const char* filepath,
                                            int* predicted_class,
                                            float* probabilities)
{
    if (!s_initialized)
    {
        printf("[CNN] Error: Classifier not initialized. Call init() first.\n");
        return false;
    }

    if (filepath == NULL || predicted_class == NULL || probabilities == NULL)
    {
        printf("[CNN] Error: Null pointer argument\n");
        return false;
    }

    tiny_error_t ret = tiny_ai_cnn_infer_from_csv(filepath, probabilities, predicted_class);
    if (ret != TINY_OK)
    {
        printf("[CNN] Inference failed: %d\n", ret);
        return false;
    }

    return true;
}

bool CNNEventClassifier::classify_from_data(const float* raw_data,
                                             int* predicted_class,
                                             float* probabilities)
{
    if (!s_initialized)
    {
        printf("[CNN] Error: Classifier not initialized. Call init() first.\n");
        return false;
    }

    if (raw_data == NULL || predicted_class == NULL || probabilities == NULL)
    {
        printf("[CNN] Error: Null pointer argument\n");
        return false;
    }

    tiny_error_t ret = tiny_ai_cnn_infer_from_data(raw_data, CNN_RAW_INPUT_SAMPLES,
                                                     probabilities, predicted_class);
    if (ret != TINY_OK)
    {
        printf("[CNN] Inference failed: %d\n", ret);
        return false;
    }

    return true;
}

const char* CNNEventClassifier::get_class_name(int class_id)
{
    switch (class_id)
    {
        case 0:
            return "Earthquake";
        case 1:
            return "Impact";
        case 2:
            return "Strong Wind";
        default:
            return "Unknown";
    }
}

void CNNEventClassifier::print_results(int predicted_class, const float* probabilities)
{
    printf("\n");
    printf("========================================\n");
    printf("CNN Classification Results:\n");
    printf("========================================\n");
    printf("Predicted Class: %d (%s)\n", predicted_class, get_class_name(predicted_class));
    printf("\nProbabilities:\n");
    printf("  Earthquake:   %.4f (%.2f%%)\n", probabilities[0], probabilities[0] * 100.0f);
    printf("  Impact:       %.4f (%.2f%%)\n", probabilities[1], probabilities[1] * 100.0f);
    printf("  Strong Wind:  %.4f (%.2f%%)\n", probabilities[2], probabilities[2] * 100.0f);
    printf("========================================\n");
    printf("\n");
}

bool CNNEventClassifier::test_step1_init()
{
    printf("\n");
    printf("╔════════════════════════════════════════╗\n");
    printf("║  STEP 1: Initialize Classifier        ║\n");
    printf("╚════════════════════════════════════════╝\n");
    printf("\n");

    printf("[Step 1] Initializing FFT and classifier...\n");
    
    if (!init())
    {
        printf("[Step 1] ❌ FAILED: Initialization failed\n");
        printf("\n");
        return false;
    }
    
    printf("[Step 1] ✅ PASSED: Initialization successful\n");
    printf("  - FFT initialized (size: 4096)\n");
    printf("  - Classifier ready for inference\n");
    printf("\n");
    
    return true;
}

bool CNNEventClassifier::test_step2_init_sdcard()
{
    printf("\n");
    printf("╔════════════════════════════════════════╗\n");
    printf("║  STEP 2: Check SD Card Status          ║\n");
    printf("╚════════════════════════════════════════╝\n");
    printf("\n");

    printf("[Step 2] Checking SD card status...\n");

#ifdef ESP_PLATFORM
    // Check if SD card is already mounted by trying to access the mount point
    // SD card should already be initialized in main program
    struct stat st;
    if (stat("/sdcard", &st) == 0)
    {
        printf("[Step 2] ✅ PASSED: SD card is already mounted\n");
        printf("  - Mount point: /sdcard\n");
        printf("  - Ready for file operations\n");
        printf("  - Note: SD card was initialized in main program\n");
        printf("\n");
        return true;
    }
    else
    {
        printf("[Step 2] ⚠️  WARNING: SD card not available\n");
        printf("  - Mount point /sdcard not found\n");
        printf("  - TXT file tests will be skipped\n");
        printf("  - Please ensure SD card is initialized in main program\n");
        printf("\n");
        return false;
    }
#else
    printf("[Step 2] ⏭️  SKIPPED: Not ESP32 platform\n");
    printf("  - SD card test unavailable on this platform\n");
    printf("\n");
    return false;
#endif
}

void CNNEventClassifier::test_step3_csv_inference(bool sd_card_ready)
{
    printf("\n");
    printf("╔════════════════════════════════════════╗\n");
    printf("║  STEP 3: TXT File Reading & Preprocess║\n");
    printf("╚════════════════════════════════════════╝\n");
    printf("\n");

    if (!sd_card_ready)
    {
        printf("[Step 3] ⏭️  SKIPPED: SD card not available\n");
        printf("  - Cannot read TXT file without SD card\n");
        printf("\n");
        return;
    }

    printf("[Step 3] Testing TXT file reading...\n");
    printf("  - Reading EQ-00001.txt from SD card\n");
    printf("  - Format: One float value per line (3000 samples)\n");
    printf("\n");

    const char* filepath = "/sdcard/EQ-00001.txt";
    
    // Allocate array from PSRAM to avoid stack overflow (3000 floats = 12KB)
    float* data_array = NULL;
    
#ifdef ESP_PLATFORM
    // Try to allocate from PSRAM first
    data_array = (float*)heap_caps_malloc(CNN_RAW_INPUT_SAMPLES * sizeof(float), MALLOC_CAP_SPIRAM);
    if (data_array == NULL)
    {
        // Fallback to internal RAM if PSRAM is not available
        printf("[Step 3] ⚠️  WARNING: PSRAM allocation failed, using internal RAM\n");
        data_array = (float*)malloc(CNN_RAW_INPUT_SAMPLES * sizeof(float));
        if (data_array == NULL)
        {
            printf("[Step 3] ❌ FAILED: Memory allocation failed\n");
            printf("  - Cannot allocate %d floats (%zu bytes)\n", 
                   CNN_RAW_INPUT_SAMPLES, CNN_RAW_INPUT_SAMPLES * sizeof(float));
            printf("\n");
            return;
        }
    }
    else
    {
        printf("[Step 3] ✅ Memory allocated from PSRAM\n");
        printf("  - Size: %d floats (%zu bytes)\n", 
               CNN_RAW_INPUT_SAMPLES, CNN_RAW_INPUT_SAMPLES * sizeof(float));
    }
#else
    // For non-ESP platforms, use standard malloc
    data_array = (float*)malloc(CNN_RAW_INPUT_SAMPLES * sizeof(float));
    if (data_array == NULL)
    {
        printf("[Step 3] ❌ FAILED: Memory allocation failed\n");
        printf("\n");
        return;
    }
#endif

    printf("\n");
    printf("[Step 3] Opening file: %s\n", filepath);
    
    // Open file
    FILE* file = fopen(filepath, "r");
    if (file == NULL)
    {
        printf("[Step 3] ❌ FAILED: Cannot open file\n");
        printf("  - File path: %s\n", filepath);
        printf("  - Error: File not found or cannot be opened\n");
#ifdef ESP_PLATFORM
        heap_caps_free(data_array);
#else
        free(data_array);
#endif
        printf("\n");
        return;
    }

    printf("[Step 3] ✅ File opened successfully\n");
    printf("\n");
    printf("[Step 3] Reading data line by line...\n");

    // Read data line by line
    char line_buffer[128];  // Buffer for reading each line
    int count = 0;
    int line_number = 0;

    while (count < CNN_RAW_INPUT_SAMPLES && fgets(line_buffer, sizeof(line_buffer), file) != NULL)
    {
        line_number++;
        
        // Skip empty lines
        if (line_buffer[0] == '\n' || line_buffer[0] == '\r' || line_buffer[0] == '\0')
        {
            continue;
        }

        // Remove trailing newline
        size_t len = strlen(line_buffer);
        if (len > 0 && (line_buffer[len - 1] == '\n' || line_buffer[len - 1] == '\r'))
        {
            line_buffer[len - 1] = '\0';
        }

        // Parse float value
        char* endptr;
        float value = strtof(line_buffer, &endptr);
        
        // Check if conversion was successful
        if (endptr == line_buffer || *endptr != '\0')
        {
            printf("[Step 3] ⚠️  WARNING: Failed to parse line %d: '%s'\n", line_number, line_buffer);
            continue;
        }

        // Store value in array
        data_array[count] = value;
        count++;

        // Print progress every 500 samples
        if (count % 500 == 0)
        {
            printf("[Step 3] Progress: %d/%d samples read\n", count, CNN_RAW_INPUT_SAMPLES);
        }
    }

    fclose(file);

    printf("\n");
    printf("[Step 3] ✅ File reading complete\n");
    printf("  - Total samples read: %d/%d\n", count, CNN_RAW_INPUT_SAMPLES);
    printf("\n");

    if (count != CNN_RAW_INPUT_SAMPLES)
    {
        printf("[Step 3] ⚠️  WARNING: Expected %d samples, but read %d\n", 
               CNN_RAW_INPUT_SAMPLES, count);
        printf("\n");
    }

    // Print statistics
    printf("\n");
    printf("╔════════════════════════════════════════╗\n");
    printf("║  Data Statistics                       ║\n");
    printf("╚════════════════════════════════════════╝\n");
    
    float min_val = data_array[0];
    float max_val = data_array[0];
    float sum = 0.0f;
    
    for (int i = 0; i < count; i++)
    {
        if (data_array[i] < min_val) min_val = data_array[i];
        if (data_array[i] > max_val) max_val = data_array[i];
        sum += data_array[i];
    }
    
    float mean = sum / count;
    
    printf("  Total samples: %d\n", count);
    printf("  Minimum value: %.6f\n", min_val);
    printf("  Maximum value: %.6f\n", max_val);
    printf("  Mean value:    %.6f\n", mean);
    printf("\n");

    // Print first 10 and last 10 samples
    printf("╔════════════════════════════════════════╗\n");
    printf("║  First 10 samples:                     ║\n");
    printf("╚════════════════════════════════════════╝\n");
    for (int i = 0; i < 10 && i < count; i++)
    {
        printf("  [%4d]: %.6f\n", i, data_array[i]);
    }
    printf("\n");

    printf("╔════════════════════════════════════════╗\n");
    printf("║  Last 10 samples:                      ║\n");
    printf("╚════════════════════════════════════════╝\n");
    int start_idx = (count > 10) ? (count - 10) : 0;
    for (int i = start_idx; i < count; i++)
    {
        printf("  [%4d]: %.6f\n", i, data_array[i]);
    }
    printf("\n");

    // Now perform FFT on the loaded data using tiny_dsp
    printf("╔════════════════════════════════════════╗\n");
    printf("║  FFT Processing (tiny_dsp)             ║\n");
    printf("╚════════════════════════════════════════╝\n");
    printf("\n");

    if (count != CNN_RAW_INPUT_SAMPLES)
    {
        printf("[Step 3] ⚠️  WARNING: Expected %d samples, but read %d\n", 
               CNN_RAW_INPUT_SAMPLES, count);
        printf("  - FFT will use available samples\n");
        printf("\n");
    }

    // FFT requires power of 2, so pad to 4096 (2^12, next power of 2 >= 3000)
    const int fft_size = 4096;
    printf("[Step 3] Preparing FFT...\n");
    printf("  - Input samples: %d\n", count);
    printf("  - FFT size: %d (zero-padded from %d)\n", fft_size, count);
    printf("  - Window: None (rectangular)\n");
    printf("\n");

    // Allocate memory for padded input and FFT output
    float* padded_input = NULL;
    float* fft_result = NULL;
    float* magnitude = NULL;

#ifdef ESP_PLATFORM
    // Allocate from PSRAM
    padded_input = (float*)heap_caps_malloc(fft_size * sizeof(float), MALLOC_CAP_SPIRAM);
    fft_result = (float*)heap_caps_malloc(fft_size * 2 * sizeof(float), MALLOC_CAP_SPIRAM); // Complex output
    magnitude = (float*)heap_caps_malloc(fft_size * sizeof(float), MALLOC_CAP_SPIRAM);
    
    if (padded_input == NULL || fft_result == NULL || magnitude == NULL)
    {
        printf("[Step 3] ⚠️  WARNING: PSRAM allocation failed, using internal RAM\n");
        if (padded_input == NULL) padded_input = (float*)malloc(fft_size * sizeof(float));
        if (fft_result == NULL) fft_result = (float*)malloc(fft_size * 2 * sizeof(float));
        if (magnitude == NULL) magnitude = (float*)malloc(fft_size * sizeof(float));
    }
#else
    padded_input = (float*)malloc(fft_size * sizeof(float));
    fft_result = (float*)malloc(fft_size * 2 * sizeof(float));
    magnitude = (float*)malloc(fft_size * sizeof(float));
#endif

    if (padded_input == NULL || fft_result == NULL || magnitude == NULL)
    {
        printf("[Step 3] ❌ FAILED: Memory allocation failed for FFT\n");
#ifdef ESP_PLATFORM
        if (padded_input) heap_caps_free(padded_input);
        if (fft_result) heap_caps_free(fft_result);
        if (magnitude) heap_caps_free(magnitude);
#else
        if (padded_input) free(padded_input);
        if (fft_result) free(fft_result);
        if (magnitude) free(magnitude);
#endif
        // Free original data array
#ifdef ESP_PLATFORM
        heap_caps_free(data_array);
#else
        free(data_array);
#endif
        return;
    }

    // Zero-pad the input signal
    printf("[Step 3] Zero-padding input signal...\n");
    for (int i = 0; i < count; i++)
    {
        padded_input[i] = data_array[i];
    }
    for (int i = count; i < fft_size; i++)
    {
        padded_input[i] = 0.0f;
    }
    printf("  ✅ Zero-padding complete\n");
    printf("  - Copied %d samples, padded %d zeros\n", count, fft_size - count);
    printf("\n");

    // Perform FFT
    printf("[Step 3] Performing FFT...\n");
    tiny_error_t fft_ret = tiny_fft_f32(padded_input, fft_size, fft_result, TINY_FFT_WINDOW_NONE);
    if (fft_ret != TINY_OK)
    {
        printf("[Step 3] ❌ FAILED: FFT computation failed (error: %d)\n", fft_ret);
        printf("  - Check FFT initialization\n");
        printf("  - Verify input parameters\n");
        printf("\n");
        
        // Free memory
#ifdef ESP_PLATFORM
        heap_caps_free(padded_input);
        heap_caps_free(fft_result);
        heap_caps_free(magnitude);
        heap_caps_free(data_array);
#else
        free(padded_input);
        free(fft_result);
        free(magnitude);
        free(data_array);
#endif
        return;
    }
    printf("  ✅ FFT computation complete\n");
    printf("\n");

    // Calculate magnitude spectrum
    printf("[Step 3] Calculating magnitude spectrum...\n");
    fft_ret = tiny_fft_magnitude_f32(fft_result, fft_size, magnitude);
    if (fft_ret != TINY_OK)
    {
        printf("[Step 3] ❌ FAILED: Magnitude calculation failed (error: %d)\n", fft_ret);
        printf("\n");
        
        // Free memory
#ifdef ESP_PLATFORM
        heap_caps_free(padded_input);
        heap_caps_free(fft_result);
        heap_caps_free(magnitude);
        heap_caps_free(data_array);
#else
        free(padded_input);
        free(fft_result);
        free(magnitude);
        free(data_array);
#endif
        return;
    }
    printf("  ✅ Magnitude spectrum calculated\n");
    printf("\n");

    // Print FFT results summary
    printf("╔════════════════════════════════════════╗\n");
    printf("║  FFT Results (Summary)                 ║\n");
    printf("╚════════════════════════════════════════╝\n");
    
    // Find peak frequency (DC component is at index 0, skip it)
    float max_magnitude = magnitude[1];
    int peak_bin = 1;
    for (int i = 2; i < fft_size / 2; i++)  // Only check positive frequencies
    {
        if (magnitude[i] > max_magnitude)
        {
            max_magnitude = magnitude[i];
            peak_bin = i;
        }
    }

    printf("  Peak frequency bin: %d\n", peak_bin);
    printf("  Peak magnitude: %.6f\n", max_magnitude);
    printf("  First 5 magnitude values: ");
    for (int i = 0; i < 5 && i < fft_size; i++)
    {
        printf("%.6f ", magnitude[i]);
    }
    printf("\n\n");

    // Free FFT-related memory
#ifdef ESP_PLATFORM
    heap_caps_free(padded_input);
    heap_caps_free(fft_result);
    heap_caps_free(magnitude);
#else
    free(padded_input);
    free(fft_result);
    free(magnitude);
#endif

    // ========================================================================
    // COMPLETE PREPROCESSING PIPELINE (matching prenn.py)
    // ========================================================================
    printf("\n");
    printf("╔════════════════════════════════════════╗\n");
    printf("║  Complete Preprocessing Pipeline       ║\n");
    printf("╚════════════════════════════════════════╝\n");
    printf("\n");
    printf("[Step 3] Running complete preprocessing (matching prenn.py)...\n");
    printf("  - Frequency domain: FFT -> Power spectrum -> dB -> Normalize -> Resample\n");
    printf("  - Time domain: Decimation -> Normalize -> Resample\n");
    printf("  - Output length: %d features (64 time + 64 frequency)\n", CNN_INPUT_LENGTH);
    printf("\n");

    // Allocate memory for preprocessed output
    float* preprocessed_output = NULL;
#ifdef ESP_PLATFORM
    preprocessed_output = (float*)heap_caps_malloc(CNN_INPUT_LENGTH * sizeof(float), MALLOC_CAP_SPIRAM);
    if (preprocessed_output == NULL)
    {
        printf("[Step 3] ⚠️  WARNING: PSRAM allocation failed, using internal RAM\n");
        preprocessed_output = (float*)malloc(CNN_INPUT_LENGTH * sizeof(float));
    }
#else
    preprocessed_output = (float*)malloc(CNN_INPUT_LENGTH * sizeof(float));
#endif

    if (preprocessed_output == NULL)
    {
        printf("[Step 3] ❌ FAILED: Memory allocation failed for preprocessed output\n");
        printf("  - Cannot allocate %d floats (%zu bytes)\n", 
               CNN_INPUT_LENGTH, CNN_INPUT_LENGTH * sizeof(float));
        printf("\n");
        
        // Free original data array
#ifdef ESP_PLATFORM
        heap_caps_free(data_array);
#else
        free(data_array);
#endif
        return;
    }

    // Call preprocessing function
    printf("[Step 3] Calling cnn_preprocessor_preprocess()...\n");
    printf("  - Input: %d samples\n", count);
    printf("  - Expected output: %d features\n", CNN_INPUT_LENGTH);
    printf("  - Note: FFT should be initialized in Step 1\n");
    printf("\n");
    
    // Measure preprocessing time
    TinyTimeMark_t preprocess_start_time = tiny_get_running_time();
    
    tiny_error_t preprocess_ret = cnn_preprocessor_preprocess(
        data_array, count, preprocessed_output, CNN_INPUT_LENGTH);
    
    TinyTimeMark_t preprocess_end_time = tiny_get_running_time();
    TinyTimeMark_t preprocess_time_us = preprocess_end_time - preprocess_start_time;
    float preprocess_time_ms = preprocess_time_us / 1000.0f;
    
    // Decode error code for better debugging
    const char* error_msg = "Unknown error";
    if (preprocess_ret == TINY_OK)
    {
        error_msg = "Success";
    }
    else if (preprocess_ret == TINY_ERR_DSP_NULL_POINTER)
    {
        error_msg = "NULL pointer";
    }
    else if (preprocess_ret == TINY_ERR_DSP_INVALID_PARAM)
    {
        error_msg = "Invalid parameter";
    }
    else if (preprocess_ret == TINY_ERR_DSP_INVALID_LENGTH)
    {
        error_msg = "Invalid length";
    }
    else if (preprocess_ret == TINY_ERR_DSP_UNINITIALIZED)
    {
        error_msg = "Uninitialized (FFT not initialized)";
    }
    else if (preprocess_ret == TINY_ERR_DSP_REINITIALIZED)
    {
        error_msg = "Reinitialized (FFT already initialized)";
    }
    else if (preprocess_ret == TINY_ERR_DSP_MEMORY_ALLOC)
    {
        error_msg = "Memory allocation failed";
    }
    else if (preprocess_ret == 524293 || preprocess_ret == 0x80005)
    {
        error_msg = "ESP32 DSP Error (0x80005) - Check ESP-IDF logs for details";
    }
    
    if (preprocess_ret != TINY_OK)
    {
        printf("[Step 3] ❌ FAILED: Preprocessing failed\n");
        printf("  - Error code: %d (0x%X)\n", preprocess_ret, preprocess_ret);
        printf("  - Error message: %s\n", error_msg);
        printf("  - Input length: %d\n", count);
        printf("  - Expected output length: %d\n", CNN_INPUT_LENGTH);
        printf("\n");
        
        // Try to print whatever data we have (may be partially processed or zero)
        printf("╔════════════════════════════════════════╗\n");
        printf("║  Partial Preprocessed Data (if any)   ║\n");
        printf("╚════════════════════════════════════════╝\n");
        printf("\n");
        printf("Note: Data may be uninitialized or partially processed\n");
        printf("\n");
        
        // Print all 128 values even if preprocessing failed
        printf("All %d preprocessed features:\n", CNN_INPUT_LENGTH);
        for (int i = 0; i < CNN_INPUT_LENGTH; i++)
        {
            printf("  [%3d]: %12.6f", i, preprocessed_output[i]);
            if ((i + 1) % 4 == 0) printf("\n");
        }
        if (CNN_INPUT_LENGTH % 4 != 0) printf("\n");
        printf("\n");
        
        // Free memory
#ifdef ESP_PLATFORM
        heap_caps_free(preprocessed_output);
        heap_caps_free(data_array);
#else
        free(preprocessed_output);
        free(data_array);
#endif
        return;
    }

    printf("  ✅ Preprocessing complete\n");
    printf("  ⏱️  Preprocessing time: %.2f ms (%.0f us)\n", preprocess_time_ms, (float)preprocess_time_us);
    printf("\n");

    // Print preprocessing results summary
    printf("╔════════════════════════════════════════╗\n");
    printf("║  Preprocessed Data (128 features)     ║\n");
    printf("╚════════════════════════════════════════╝\n");
    
    // Calculate statistics
    float preprocessed_min = preprocessed_output[0];
    float preprocessed_max = preprocessed_output[0];
    float preprocessed_sum = 0.0f;
    for (int i = 0; i < CNN_INPUT_LENGTH; i++)
    {
        if (preprocessed_output[i] < preprocessed_min) preprocessed_min = preprocessed_output[i];
        if (preprocessed_output[i] > preprocessed_max) preprocessed_max = preprocessed_output[i];
        preprocessed_sum += preprocessed_output[i];
    }
    float preprocessed_mean = preprocessed_sum / CNN_INPUT_LENGTH;

    float preprocessed_variance = 0.0f;
    for (int i = 0; i < CNN_INPUT_LENGTH; i++)
    {
        float diff = preprocessed_output[i] - preprocessed_mean;
        preprocessed_variance += diff * diff;
    }
    float preprocessed_std = sqrtf(preprocessed_variance / CNN_INPUT_LENGTH);

    printf("  Statistics: Min=%.6f, Max=%.6f, Mean=%.6f, Std=%.6f\n", 
           preprocessed_min, preprocessed_max, preprocessed_mean, preprocessed_std);
    printf("\n");
    
    // Visualize using tiny_view
    printf("╔════════════════════════════════════════╗\n");
    printf("║  Visualization (tiny_view)            ║\n");
    printf("╚════════════════════════════════════════╝\n");
    printf("\n");
    
    // Visualize time domain part (first 64 features)
    printf("Time Domain Features (0-63):\n");
    tiny_view_signal_f32(preprocessed_output, CNN_INPUT_LENGTH / 2, 64, 16, 0, 0, 
                         "Time Domain (Decimated & Normalized)");
    printf("\n");
    
    // Visualize frequency domain part (last 64 features)
    printf("Frequency Domain Features (64-127):\n");
    tiny_view_signal_f32(preprocessed_output + CNN_INPUT_LENGTH / 2, CNN_INPUT_LENGTH / 2, 64, 16, 0, 0,
                         "Frequency Domain (Power Spectrum dB, Normalized)");
    printf("\n");
    
    // Visualize complete preprocessed signal (all 128 features)
    printf("Complete Preprocessed Signal (128 features):\n");
    tiny_view_signal_f32(preprocessed_output, CNN_INPUT_LENGTH, 80, 20, 0, 0,
                         "Complete Preprocessed Signal (Time + Frequency)");
    printf("\n");
    
    // Print all 128 features in compact format (comma-separated, single line)
    printf("All 128 features (comma-separated): ");
    for (int i = 0; i < CNN_INPUT_LENGTH; i++)
    {
        printf("%.6f", preprocessed_output[i]);
        if (i < CNN_INPUT_LENGTH - 1) printf(",");
    }
    printf("\n\n");

    // ========================================================================
    // CNN INFERENCE
    // ========================================================================
    printf("╔════════════════════════════════════════╗\n");
    printf("║  CNN Inference                         ║\n");
    printf("╚════════════════════════════════════════╝\n");
    printf("\n");
    
    printf("[Step 3] Running CNN inference...\n");
    printf("  - Input: 128 preprocessed features\n");
    printf("  - Model: Conv1D -> BatchNorm -> ReLU -> GlobalAvgPool -> Linear\n");
    printf("  - Output: 3 class probabilities\n");
    printf("\n");
    
    // Allocate memory for CNN output (logits)
    float logits[CNN_OUTPUT_CLASSES];
    
    // Measure CNN inference time
    TinyTimeMark_t inference_start_time = tiny_get_running_time();
    
    // Run CNN inference
    tiny_error_t inference_ret = cnn_inference_forward(preprocessed_output, logits, CNN_INPUT_LENGTH);
    
    TinyTimeMark_t inference_end_time = tiny_get_running_time();
    TinyTimeMark_t inference_time_us = inference_end_time - inference_start_time;
    float inference_time_ms = inference_time_us / 1000.0f;
    
    if (inference_ret != TINY_OK)
    {
        printf("[Step 3] ❌ FAILED: CNN inference failed\n");
        printf("  - Error code: %d (0x%X)\n", inference_ret, inference_ret);
        printf("\n");
        
        // Free memory
#ifdef ESP_PLATFORM
        heap_caps_free(preprocessed_output);
        heap_caps_free(data_array);
#else
        free(preprocessed_output);
        free(data_array);
#endif
        return;
    }
    
    printf("  ✅ CNN inference complete\n");
    printf("  ⏱️  CNN inference time: %.2f ms (%.0f us)\n", inference_time_ms, (float)inference_time_us);
    printf("\n");
    
    // Apply softmax to get probabilities
    float probabilities[CNN_OUTPUT_CLASSES];
    
    // Find max for numerical stability
    float max_logit = logits[0];
    for (int i = 1; i < CNN_OUTPUT_CLASSES; i++)
    {
        if (logits[i] > max_logit)
        {
            max_logit = logits[i];
        }
    }
    
    // Compute softmax
    float sum_exp = 0.0f;
    for (int i = 0; i < CNN_OUTPUT_CLASSES; i++)
    {
        probabilities[i] = expf(logits[i] - max_logit);
        sum_exp += probabilities[i];
    }
    
    // Normalize
    if (sum_exp > 0.0f)
    {
        for (int i = 0; i < CNN_OUTPUT_CLASSES; i++)
        {
            probabilities[i] /= sum_exp;
        }
    }
    
    // Find predicted class (argmax)
    int predicted_class = 0;
    float max_prob = probabilities[0];
    for (int i = 1; i < CNN_OUTPUT_CLASSES; i++)
    {
        if (probabilities[i] > max_prob)
        {
            max_prob = probabilities[i];
            predicted_class = i;
        }
    }
    
    // Print inference results
    printf("╔════════════════════════════════════════╗\n");
    printf("║  Classification Results                ║\n");
    printf("╚════════════════════════════════════════╝\n");
    printf("\n");
    printf("  Logits (before softmax):\n");
    printf("    [0] %.6f (Earthquake)\n", logits[0]);
    printf("    [1] %.6f (Impact)\n", logits[1]);
    printf("    [2] %.6f (Strong Wind)\n", logits[2]);
    printf("\n");
    printf("  Probabilities (after softmax):\n");
    printf("    [0] %.6f (%.2f%%) - Earthquake\n", probabilities[0], probabilities[0] * 100.0f);
    printf("    [1] %.6f (%.2f%%) - Impact\n", probabilities[1], probabilities[1] * 100.0f);
    printf("    [2] %.6f (%.2f%%) - Strong Wind\n", probabilities[2], probabilities[2] * 100.0f);
    printf("\n");
    printf("  Predicted Class: %d (%s)\n", predicted_class, get_class_name(predicted_class));
    printf("  Confidence: %.2f%%\n", max_prob * 100.0f);
    printf("\n");
    
    // Print time statistics summary
    printf("╔════════════════════════════════════════╗\n");
    printf("║  Time Statistics                        ║\n");
    printf("╚════════════════════════════════════════╝\n");
    printf("\n");
    printf("  Preprocessing: %.2f ms (%.0f us)\n", preprocess_time_ms, (float)preprocess_time_us);
    printf("  CNN Inference: %.2f ms (%.0f us)\n", inference_time_ms, (float)inference_time_us);
    float total_time_ms = preprocess_time_ms + inference_time_ms;
    TinyTimeMark_t total_time_us = preprocess_time_us + inference_time_us;
    printf("  Total:         %.2f ms (%.0f us)\n", total_time_ms, (float)total_time_us);
    printf("\n");

    // Free preprocessed output memory
#ifdef ESP_PLATFORM
    heap_caps_free(preprocessed_output);
#else
    free(preprocessed_output);
#endif

    // Free allocated memory
#ifdef ESP_PLATFORM
    heap_caps_free(data_array);
#else
    free(data_array);
#endif

    printf("[Step 3] ✅ Test complete\n");
    printf("\n");
}

void CNNEventClassifier::test_step4_raw_data_inference()
{
    printf("\n");
    printf("╔════════════════════════════════════════╗\n");
    printf("║  STEP 4: Raw Data Inference Test       ║\n");
    printf("╚════════════════════════════════════════╝\n");
    printf("\n");

    printf("[Step 4] Testing raw data inference...\n");
    printf("  - Generating synthetic test signal\n");
    printf("  - Signal type: Sine wave (10 Hz)\n");
    printf("  - Length: %d samples\n", CNN_RAW_INPUT_SAMPLES);
    printf("\n");

    float synthetic_data[CNN_RAW_INPUT_SAMPLES];
    
    // Generate synthetic test signal (simple sine wave)
    for (int i = 0; i < CNN_RAW_INPUT_SAMPLES; i++)
    {
        synthetic_data[i] = 0.1f * sinf(2.0f * 3.14159f * 10.0f * i / CNN_RAW_INPUT_SAMPLES);
    }

    printf("[Step 4] Processing synthetic data...\n");
    printf("  - Preprocessing: FFT + Decimation\n");
    printf("  - Running CNN inference...\n");
    printf("\n");

    int predicted_class;
    float probabilities[3];

    if (classify_from_data(synthetic_data, &predicted_class, probabilities))
    {
        printf("[Step 4] ✅ PASSED: Raw data inference successful\n");
        print_results(predicted_class, probabilities);
    }
    else
    {
        printf("[Step 4] ❌ FAILED: Raw data inference failed\n");
        printf("  - Check preprocessing pipeline\n");
        printf("  - Verify CNN model parameters\n");
        printf("\n");
    }
}

void CNNEventClassifier::test_all()
{
    printf("\n");
    printf("╔═══════════════════════════════════════════════════════════╗\n");
    printf("║                                                           ║\n");
    printf("║     CNN Event Classifier - Complete Pipeline Test       ║\n");
    printf("║     (Data Loading -> Preprocessing -> Inference)        ║\n");
    printf("║                                                           ║\n");
    printf("╚═══════════════════════════════════════════════════════════╝\n");
    printf("\n");

    // Step 1: Initialize classifier (FFT and other components)
    if (!test_step1_init())
    {
        printf("╔════════════════════════════════════════╗\n");
        printf("║  TEST SUITE ABORTED                    ║\n");
        printf("║  Reason: Step 1 (Init) failed         ║\n");
        printf("╚════════════════════════════════════════╝\n");
        printf("\n");
        return;
    }

    // Step 2: Initialize SD card
    bool sd_card_ready = test_step2_init_sdcard();

    // Step 3: Test TXT file reading, preprocessing, and CNN inference
    test_step3_csv_inference(sd_card_ready);

    // Step 4: Test raw data inference (optional)
    // test_step4_raw_data_inference();

    // Final summary
    printf("\n");
    printf("╔═══════════════════════════════════════════════════════════╗\n");
    printf("║                                                           ║\n");
    printf("║          CNN INFERENCE PIPELINE TEST COMPLETE             ║\n");
    printf("║                                                           ║\n");
    printf("╚═══════════════════════════════════════════════════════════╝\n");
    printf("\n");
}

#endif // __cplusplus

#ifdef __cplusplus
extern "C"
{
#endif

void cnn_event_classifier_test_all(void)
{
#ifdef __cplusplus
    CNNEventClassifier::test_all();
#else
    // C-only implementation (if needed)
    printf("[CNN] C interface test - use C++ version for full functionality\n");
#endif
}

#ifdef __cplusplus
}
#endif

