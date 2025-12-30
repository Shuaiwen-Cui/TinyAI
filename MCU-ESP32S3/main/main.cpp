/**
 * @file main.cpp
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief 
 * @version 1.0
 * @date 2024-11-17
 * 
 * @copyright Copyright (c) 2024
 * 
 */

/* Dependencies */
// Basic
#include "esp_system.h"
#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "esp_flash.h"
#include "nvs_flash.h"
#include "esp_log.h"

// RTOS
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_task_wdt.h"

// BSP
#include "node_led.h"
#include "node_exit.h"
#include "node_spi.h"
#include "node_lcd.h"
#include "node_timer.h"
#include "node_rtc.h"
#include "node_sdcard.h"

// TinyMath TinyDSP TinyAI
#include "tiny_math.h"
#include "tiny_dsp.h"
#include "tiny_ai.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Entry point of the program
 * @param None
 * @retval None
 */
void app_main(void)
{
    #ifdef ESP_PLATFORM
    // Add current task to watchdog (watchdog is already initialized by ESP-IDF)
    esp_task_wdt_add(NULL);
#endif

    esp_err_t ret;
    uint32_t flash_size;
    esp_chip_info_t chip_info;

    // Initialize NVS
    ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND)
    {
        ESP_ERROR_CHECK(nvs_flash_erase()); // Erase if needed
        ret = nvs_flash_init();
    }

    // Get FLASH size
    esp_flash_get_size(NULL, &flash_size);
    esp_chip_info(&chip_info);

    // Display CPU core count
    printf("CPU Cores: %d\n", chip_info.cores);

    // Display FLASH size
    printf("Flash size: %ld MB flash\n", flash_size / (1024 * 1024));

    // Display PSRAM size (ESP-IDF v6.0 compatible)
    // In v6.0, esp_psram.h was removed, use heap_caps instead
    size_t psram_total = heap_caps_get_total_size(MALLOC_CAP_SPIRAM);
    size_t psram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    if (psram_total > 0) {
        printf("PSRAM size: %zu bytes total, %zu bytes free\n", psram_total, psram_free);
    } else {
        printf("PSRAM: Not available\n");
    }

    // BSP Initialization
    led_init();
    exit_init();
    spi2_init();
    lcd_init();

    // spiffs_test();                                                  /* Run SPIFFS test */
    while (sd_card_init())                               /* SD card not detected */
    {
        lcd_show_string(0, 0, 200, 16, 16, (char*)"SD Card Error!", RED);
        vTaskDelay(500);
        lcd_show_string(0, 20, 200, 16, 16, (char*)"Please Check!", RED);
        vTaskDelay(500);
    }

    // clean the screen
    lcd_clear(WHITE);

    lcd_show_string(0, 0, 200, 16, 16, (char*)"SD Initialized!", RED);

    sd_card_test_filesystem();                                        /* Run SD card test */

    lcd_show_string(0, 0, 200, 16, 16, (char*)"SD Tested CSW! ", RED);

    // sd_card_unmount();  // will not be successful since LCD still uses the same SPI bus


    // Test CNN Event Classifier
    printf("\n");
    printf("========================================\n");
    printf("Starting CNN Event Classifier Test\n");
    printf("========================================\n");
    printf("\n");
    
    CNNEventClassifier::test_all();


    #ifdef ESP_PLATFORM
    while (1)
    {
        led_toggle();
        vTaskDelay(1000);
        esp_task_wdt_reset();
    }
#endif    
}

#ifdef __cplusplus
}
#endif