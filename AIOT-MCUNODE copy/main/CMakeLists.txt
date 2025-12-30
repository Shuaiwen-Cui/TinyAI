# Define source directories
set(src_dirs
    .
)

# Define include directories
set(include_dirs
    .
    ../middleware/tiny_ai/cnn
)

# Define required components
set(requires
    tiny_ai
    tiny_dsp
    tiny_math
    node_led
    node_exit
    node_spi
    node_lcd
    node_timer
    node_rtc
    node_sdcard
    node_wifi
    node_mqtt
    nvs_flash
)

# Register the component
idf_component_register(
    SRC_DIRS ${src_dirs}
    INCLUDE_DIRS ${include_dirs}
    REQUIRES ${requires}
)

# Add compilation options
# component_compile_options(-ffast-math -O3 -Wno-error=format -Wno-format)