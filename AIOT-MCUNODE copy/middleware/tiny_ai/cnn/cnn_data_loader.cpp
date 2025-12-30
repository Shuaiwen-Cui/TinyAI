/**
 * @file cnn_data_loader.cpp
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief CNN Data Loader - TXT file reading implementation (single column format)
 * @version 1.0
 * @date 2025-12-29
 * @copyright Copyright (c) 2025
 */

#include "cnn_data_loader.h"

#ifdef ESP_PLATFORM
#include "esp_log.h"
#include "esp_task_wdt.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <errno.h>
#include <string.h>
static const char *TAG_CNN_DATA = "CNN_DATA_LOADER";
#endif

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
#ifdef ESP_PLATFORM
        ESP_LOGE(TAG_CNN_DATA, "Invalid parameters: NULL pointer");
#endif
        return TINY_ERR_DSP_NULL_POINTER;
    }

#ifdef ESP_PLATFORM
    // Debug: Print filepath details
    ESP_LOGI(TAG_CNN_DATA, "Loading TXT file: %s", filepath);
    ESP_LOGI(TAG_CNN_DATA, "Filepath length: %zu", strlen(filepath));
    ESP_LOGI(TAG_CNN_DATA, "Filepath pointer: %p", (void*)filepath);
    ESP_LOGI(TAG_CNN_DATA, "Output buffer: %p", (void*)output);
    ESP_LOGI(TAG_CNN_DATA, "Num samples ptr: %p", (void*)num_samples);
    
    // Validate filepath string is valid (check for common issues)
    if (strlen(filepath) == 0)
    {
        ESP_LOGE(TAG_CNN_DATA, "Filepath is empty string");
        return TINY_ERR_NOT_FOUND;
    }
    if (strlen(filepath) > 256)
    {
        ESP_LOGE(TAG_CNN_DATA, "Filepath too long: %zu", strlen(filepath));
        return TINY_ERR_NOT_FOUND;
    }
#endif

    // Open file using fopen (standard C library)
#ifdef ESP_PLATFORM
    ESP_LOGI(TAG_CNN_DATA, "Attempting to open file: %s", filepath);
    esp_task_wdt_reset();  // Reset watchdog before file operation
#endif
    
    FILE* file = fopen(filepath, "r");
    
#ifdef ESP_PLATFORM
    if (file == NULL)
    {
        ESP_LOGE(TAG_CNN_DATA, "Failed to open file: %s, errno: %d", filepath, errno);
        return TINY_ERR_NOT_FOUND;
    }
    else
    {
        ESP_LOGI(TAG_CNN_DATA, "File opened successfully: %p", (void*)file);
    }
#else
    if (file == NULL)
    {
        return TINY_ERR_NOT_FOUND;
    }
#endif

    // Read data in single column format (one value per line, no header)
    // Format: Each line contains a single float value
    // Use fread to read file in chunks to avoid watchdog timeout
    int count = 0;
    char read_line[64];  // Single float value per line, 64 bytes is sufficient
    char file_buffer[512];  // Buffer for chunk reading from file
    size_t buffer_pos = 0;
    size_t buffer_size = 0;
    bool eof_reached = false;
    
#ifdef ESP_PLATFORM
    ESP_LOGI(TAG_CNN_DATA, "Starting to read data, expecting %d samples", CNN_RAW_INPUT_SAMPLES);
    
    // Set a small buffer for the file stream to avoid large allocations
    char stream_buffer[128];
    setvbuf(file, stream_buffer, _IOFBF, sizeof(stream_buffer));
    ESP_LOGI(TAG_CNN_DATA, "File buffer set, starting to read");
#endif
    
    // Read first chunk
    buffer_size = fread(file_buffer, 1, sizeof(file_buffer), file);
    buffer_pos = 0;
    
    if (buffer_size == 0)
    {
#ifdef ESP_PLATFORM
        ESP_LOGE(TAG_CNN_DATA, "Failed to read data from: %s (file may be empty)", filepath);
#endif
        fclose(file);
        return TINY_FAIL;
    }
    
    while (count < CNN_RAW_INPUT_SAMPLES)
    {
        // Reset watchdog before processing each sample
#ifdef ESP_PLATFORM
        esp_task_wdt_reset();
        
        // Print progress every 500 samples
        if (count % 500 == 0 && count > 0)
        {
            ESP_LOGI(TAG_CNN_DATA, "Progress: %d/%d samples read", count, CNN_RAW_INPUT_SAMPLES);
        }
#endif
        
        // Read one line from buffer
        int line_pos = 0;
        int c = -1;
        
        while (line_pos < sizeof(read_line) - 1)
        {
            // If buffer is exhausted, read next chunk
            if (buffer_pos >= buffer_size)
            {
                if (eof_reached)
                {
                    // Already at EOF
                    break;
                }
                
                // Read next chunk
#ifdef ESP_PLATFORM
                esp_task_wdt_reset();  // Reset watchdog before chunk read
#endif
                buffer_size = fread(file_buffer, 1, sizeof(file_buffer), file);
                buffer_pos = 0;
                
                if (buffer_size == 0)
                {
                    // EOF reached
                    eof_reached = true;
                    if (line_pos == 0)
                    {
                        // No more data
                        break;
                    }
                    else
                    {
                        // Process last line
                        c = -1;
                        break;
                    }
                }
            }
            
            c = (unsigned char)file_buffer[buffer_pos++];
            
            if (c == '\n' || c == '\r')
            {
                // End of line - skip consecutive newlines
                if (c == '\r' && buffer_pos < buffer_size && file_buffer[buffer_pos] == '\n')
                {
                    buffer_pos++;  // Skip \n after \r
                }
                break;
            }
            
            read_line[line_pos++] = (char)c;
        }
        read_line[line_pos] = '\0';
        
        if (eof_reached && line_pos == 0)
        {
            if (count == 0)
            {
                // No data lines found
#ifdef ESP_PLATFORM
                ESP_LOGE(TAG_CNN_DATA, "Failed to read data from: %s (file may be empty)", filepath);
#endif
                fclose(file);
                return TINY_FAIL;
            }
            else
            {
                // Reached EOF before reading all samples
#ifdef ESP_PLATFORM
                ESP_LOGW(TAG_CNN_DATA, "Reached EOF at sample %d, expected %d", count, CNN_RAW_INPUT_SAMPLES);
#endif
                break;
            }
        }
        
        // Remove trailing whitespace
        while (line_pos > 0 && (read_line[line_pos - 1] == ' ' || read_line[line_pos - 1] == '\t' || 
                                read_line[line_pos - 1] == '\r'))
        {
            read_line[--line_pos] = '\0';
        }
        
        // Skip empty lines
        if (line_pos == 0)
        {
#ifdef ESP_PLATFORM
            ESP_LOGW(TAG_CNN_DATA, "Skipping empty line at sample %d", count);
#endif
            continue;
        }
        
        // Parse single float value from this line
        char* endptr;
        float value = strtof(read_line, &endptr);
        
        // Check if conversion was successful
        if (endptr == read_line || (*endptr != '\0' && *endptr != '\r' && *endptr != '\n'))
        {
#ifdef ESP_PLATFORM
            ESP_LOGW(TAG_CNN_DATA, "Failed to parse float at sample %d: '%s'", count, read_line);
#endif
            // Continue to next line instead of failing
            continue;
        }
        
        output[count] = value;
        count++;
        
        // Reset watchdog after processing each line
#ifdef ESP_PLATFORM
        esp_task_wdt_reset();
#endif
    }

    fclose(file);
    *num_samples = count;

    // Validate sample count
    if (count != CNN_RAW_INPUT_SAMPLES)
    {
#ifdef ESP_PLATFORM
        ESP_LOGE(TAG_CNN_DATA, "Invalid sample count: expected %d, got %d", 
                 CNN_RAW_INPUT_SAMPLES, count);
#endif
        return TINY_ERR_DSP_INVALID_LENGTH;
    }

#ifdef ESP_PLATFORM
    ESP_LOGI(TAG_CNN_DATA, "Successfully loaded %d samples from: %s", count, filepath);
#endif

    return TINY_OK;
}

void cnn_data_loader_build_filepath(const char* type, 
                                     int index, 
                                     char* filepath, 
                                     size_t max_len)
{
    if (filepath == NULL || type == NULL || max_len == 0)
    {
#ifdef ESP_PLATFORM
        ESP_LOGE(TAG_CNN_DATA, "Invalid parameters for build_filepath");
#endif
        return;
    }

    // Format: /sdcard/{TYPE}-{INDEX:05d}.txt (e.g., /sdcard/EQ-00001.txt)
    // Reference: node_sdcard.c uses snprintf for file path construction
    snprintf(filepath, max_len, "%s/%s-%05d.txt", 
             CNN_SD_MOUNT_POINT, type, index);
    
#ifdef ESP_PLATFORM
    ESP_LOGI(TAG_CNN_DATA, "Built filepath: %s", filepath);
#endif
}

#ifdef __cplusplus
}
#endif

