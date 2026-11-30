idf_component_register(
    SRCS
        "src/arabic_cmd_norm.c"
        "src/arabic_cmd_bpe.c"
        "src/arabic_cmd_model.c"
        "src/arabic_cmd_weights.c"
    INCLUDE_DIRS
        "include"
    REQUIRES
        esp_timer
)
target_link_libraries(${COMPONENT_LIB} PRIVATE m)
