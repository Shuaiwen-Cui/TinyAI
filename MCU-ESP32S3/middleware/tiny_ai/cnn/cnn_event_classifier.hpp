/**
 * @file cnn_event_classifier.hpp
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief CNN Event Classifier - Test and Debug Interface
 * @version 1.0
 * @date 2025-12-29
 * @copyright Copyright (c) 2025
 *
 * @details
 * This class provides a convenient interface for testing and debugging
 * the CNN inference pipeline. It wraps the low-level CNN functions and
 * provides high-level methods for event classification.
 */

#pragma once

#include "../include/tiny_ai.h"
#include "cnn_data_loader.h"
#include "tiny_fft.h"
#include <stdio.h>

#ifdef __cplusplus

/**
 * @brief CNN Event Classifier - Test and Debug Class
 */
class CNNEventClassifier
{
public:
    /**
     * @brief Initialize the classifier
     * @return true on success, false on failure
     */
    static bool init();

    /**
     * @brief Deinitialize the classifier
     */
    static void deinit();

    /**
     * @brief Classify event from CSV file
     * 
     * @param filepath Path to CSV file (e.g., "/sdcard/EQ-00001.csv")
     * @param predicted_class Output: predicted class (0=Earthquake, 1=Impact, 2=Strong Wind)
     * @param probabilities Output: probability array [3]
     * @return true on success, false on failure
     */
    static bool classify_from_csv(const char* filepath, 
                                   int* predicted_class,
                                   float* probabilities);

    /**
     * @brief Classify event from raw data
     * 
     * @param raw_data Raw signal data (3000 samples)
     * @param predicted_class Output: predicted class
     * @param probabilities Output: probability array [3]
     * @return true on success, false on failure
     */
    static bool classify_from_data(const float* raw_data,
                                    int* predicted_class,
                                    float* probabilities);

    /**
     * @brief Get class name string
     * 
     * @param class_id Class ID (0, 1, or 2)
     * @return Class name string
     */
    static const char* get_class_name(int class_id);

    /**
     * @brief Print classification results
     * 
     * @param predicted_class Predicted class ID
     * @param probabilities Probability array [3]
     */
    static void print_results(int predicted_class, const float* probabilities);

    /**
     * @brief Test function - Run all tests
     * This function tests the CNN inference pipeline with sample data
     */
    static void test_all();

    /**
     * @brief Test Step 1: Initialize classifier
     * @return true on success, false on failure
     */
    static bool test_step1_init();

    /**
     * @brief Test Step 2: Initialize SD card
     * @return true if SD card is ready, false otherwise
     */
    static bool test_step2_init_sdcard();

    /**
     * @brief Test Step 3: Test CSV file inference
     * @param sd_card_ready Whether SD card is initialized
     */
    static void test_step3_csv_inference(bool sd_card_ready);

    /**
     * @brief Test Step 4: Test raw data inference
     */
    static void test_step4_raw_data_inference();

private:
    static bool s_initialized;
};

#endif // __cplusplus

#ifdef __cplusplus
extern "C"
{
#endif

/**
 * @brief C interface: Test CNN inference
 * This function can be called from C code
 */
void cnn_event_classifier_test_all(void);

#ifdef __cplusplus
}
#endif

