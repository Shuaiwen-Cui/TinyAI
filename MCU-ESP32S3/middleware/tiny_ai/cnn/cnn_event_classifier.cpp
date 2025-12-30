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

// SD card functions (if available)
#ifdef ESP_PLATFORM
#include "esp_err.h"
#include "esp_log.h"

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
    printf("║  STEP 2: Initialize SD Card           ║\n");
    printf("╚════════════════════════════════════════╝\n");
    printf("\n");

    printf("[Step 2] Initializing SD card...\n");

#ifdef ESP_PLATFORM
    esp_err_t ret = sd_card_init();
    if (ret != ESP_OK)
    {
        printf("[Step 2] ⚠️  WARNING: SD card initialization failed\n");
        printf("  - Error code: %d\n", ret);
        printf("  - CSV file tests will be skipped\n");
        printf("\n");
        return false;
    }
    
    printf("[Step 2] ✅ PASSED: SD card initialized\n");
    printf("  - Mount point: /sdcard\n");
    printf("  - Ready for file operations\n");
    printf("\n");
    return true;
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
    printf("║  STEP 3: CSV File Inference Test      ║\n");
    printf("╚════════════════════════════════════════╝\n");
    printf("\n");

    if (!sd_card_ready)
    {
        printf("[Step 3] ⏭️  SKIPPED: SD card not available\n");
        printf("  - Cannot test CSV file inference without SD card\n");
        printf("\n");
        return;
    }

    printf("[Step 3] Testing CSV file inference...\n");
    printf("  - Reading CSV files from SD card\n");
    printf("  - Processing and classifying each file\n");
    printf("\n");

    const char* test_files[] = {
        "/sdcard/EQ-00001.csv",
        "/sdcard/IP-00001.csv",
        "/sdcard/SW-00001.csv"
    };
    const char* test_types[] = {"Earthquake", "Impact", "Strong Wind"};

    int success_count = 0;
    int total_count = 3;

    for (int i = 0; i < total_count; i++)
    {
        printf("────────────────────────────────────────────\n");
        printf("[Step 3] Test %d/%d: %s\n", i + 1, total_count, test_types[i]);
        printf("  File: %s\n", test_files[i]);
        printf("\n");
        
        int predicted_class;
        float probabilities[3];
        
        if (classify_from_csv(test_files[i], &predicted_class, probabilities))
        {
            printf("  ✅ PASSED: Inference successful\n");
            print_results(predicted_class, probabilities);
            success_count++;
        }
        else
        {
            printf("  ❌ FAILED: Inference failed\n");
            printf("  - Check file path and format\n");
            printf("\n");
        }
    }

    printf("────────────────────────────────────────────\n");
    printf("[Step 3] Summary: %d/%d tests passed\n", success_count, total_count);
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
    printf("║     CNN Event Classifier - Complete Test Suite            ║\n");
    printf("║                                                           ║\n");
    printf("╚═══════════════════════════════════════════════════════════╝\n");
    printf("\n");

    // Step 1: Initialize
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

    // Step 3: Test CSV file inference
    test_step3_csv_inference(sd_card_ready);

    // Step 4: Test raw data inference
    test_step4_raw_data_inference();

    // Final summary
    printf("\n");
    printf("╔═══════════════════════════════════════════════════════════╗\n");
    printf("║                                                           ║\n");
    printf("║              TEST SUITE COMPLETE                          ║\n");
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

