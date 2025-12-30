/**
 * @file cnn_data_loader.h
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief CNN Data Loader - CSV file reading module
 * @version 1.0
 * @date 2025-12-29
 * @copyright Copyright (c) 2025
 *
 * @details
 * This module provides functionality to load CSV data from SD card.
 * Each CSV file contains a single DOF's data (3000 samples).
 */

#pragma once

/* DEPENDENCIES */
#include "tiny_ai_config.h"
#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
extern "C"
{
#endif

/**
 * @brief Load CSV data from file
 * 
 * @param filepath Full path to CSV file (e.g., "/sdcard/EQ-00001.csv")
 * @param output Output buffer for data (must be at least 3000 floats)
 * @param num_samples Output: number of samples read (should be 3000)
 * @return tiny_error_t TINY_OK on success, error code on failure
 */
tiny_error_t cnn_data_loader_load_csv(const char* filepath, 
                                       float* output, 
                                       int* num_samples);

/**
 * @brief Build file path from type and index
 * 
 * @param type Data type ("EQ", "IP", or "SW")
 * @param index File index (1-based, e.g., 1 for 00001.csv)
 * @param filepath Output buffer for file path
 * @param max_len Maximum length of filepath buffer
 */
void cnn_data_loader_build_filepath(const char* type, 
                                     int index, 
                                     char* filepath, 
                                     size_t max_len);

#ifdef __cplusplus
}
#endif

