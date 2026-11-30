idf_component_register(
    SRCS "main.c"
    INCLUDE_DIRS "."
    REQUIRES arabic_cmd esp_psram esp_system esp_timer freertos
)
