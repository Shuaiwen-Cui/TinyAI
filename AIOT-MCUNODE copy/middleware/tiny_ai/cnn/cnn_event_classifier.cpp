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
#include <string.h>
#include <math.h>
#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#include "esp_log.h"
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
        return true;
    }

    // Initialize FFT (required for preprocessing)
    // Use 4096 as FFT size (next power of 2 >= 3000)
    tiny_error_t ret = tiny_fft_init(4096);
    if (ret != TINY_OK)
    {
        printf("[CNN] Failed to initialize FFT: %d\n", ret);
        return false;
    }

    printf("[CNN] FFT initialized successfully\n");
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
    printf("║  STEP 3: TXT File Reading Test        ║\n");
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

    // Print all data
    printf("╔════════════════════════════════════════╗\n");
    printf("║  Data Array Contents (3000 samples)   ║\n");
    printf("╚════════════════════════════════════════╝\n");
    printf("\n");

    // Print data in columns for better readability
    const int samples_per_line = 10;
    for (int i = 0; i < count; i++)
    {
        if (i % samples_per_line == 0)
        {
            if (i > 0)
            {
                printf("\n");
            }
            printf("[%4d-%4d]: ", i, (i + samples_per_line - 1 < count) ? (i + samples_per_line - 1) : (count - 1));
        }
        printf("%10.6f  ", data_array[i]);
    }
    printf("\n");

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
    printf("║     CNN Event Classifier - File Reading Test              ║\n");
    printf("║                                                           ║\n");
    printf("╚═══════════════════════════════════════════════════════════╝\n");
    printf("\n");

    // Step 2: Initialize SD card (skip Step 1 init for now, focus on file reading)
    bool sd_card_ready = test_step2_init_sdcard();

    // Step 3: Test TXT file reading (only reading, no inference)
    test_step3_csv_inference(sd_card_ready);

    // Skip inference tests for now - focus on file reading first
    // Step 4: Test raw data inference
    // test_step4_raw_data_inference();

    // Final summary
    printf("\n");
    printf("╔═══════════════════════════════════════════════════════════╗\n");
    printf("║                                                           ║\n");
    printf("║              FILE READING TEST COMPLETE                    ║\n");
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

