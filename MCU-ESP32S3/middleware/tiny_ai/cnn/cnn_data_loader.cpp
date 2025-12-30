/**
 * @file cnn_data_loader.cpp
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief CNN Data Loader - CSV file reading implementation
 * @version 1.0
 * @date 2025-12-29
 * @copyright Copyright (c) 2025
 */

#include "cnn_data_loader.h"

#ifdef __cplusplus
extern "C"
{
#endif

tiny_error_t cnn_data_loader_load_csv(const char* filepath, 
                                       float* output, 
                                       int* num_samples)
{
    // Parameter validation
    if (filepath == NULL || output == NULL || num_samples == NULL)
    {
        return TINY_ERR_DSP_NULL_POINTER;
    }

    // Open file
    FILE* file = fopen(filepath, "r");
    if (file == NULL)
    {
        return TINY_ERR_NOT_FOUND;
    }

    // Skip header line (first line)
    char line[CNN_CSV_MAX_LINE_LEN];
    if (fgets(line, sizeof(line), file) == NULL)
    {
        fclose(file);
        return TINY_FAIL;
    }

    // Read data line (second line)
    if (fgets(line, sizeof(line), file) == NULL)
    {
        fclose(file);
        return TINY_FAIL;
    }

    // Parse CSV line
    int count = 0;
    char* token = strtok(line, ",");
    while (token != NULL && count < CNN_RAW_INPUT_SAMPLES)
    {
        output[count] = strtof(token, NULL);
        count++;
        token = strtok(NULL, ",");
    }

    fclose(file);
    *num_samples = count;

    // Validate sample count
    if (count != CNN_RAW_INPUT_SAMPLES)
    {
        return TINY_ERR_DSP_INVALID_LENGTH;
    }

    return TINY_OK;
}

void cnn_data_loader_build_filepath(const char* type, 
                                     int index, 
                                     char* filepath, 
                                     size_t max_len)
{
    if (filepath == NULL || type == NULL || max_len == 0)
    {
        return;
    }

    // Format: /sdcard/{TYPE}-{INDEX:05d}.csv (e.g., /sdcard/EQ-00001.csv)
    snprintf(filepath, max_len, "%s/%s-%05d.csv", 
             CNN_SD_MOUNT_POINT, type, index);
}

#ifdef __cplusplus
}
#endif

