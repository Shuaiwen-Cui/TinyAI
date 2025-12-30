set(src_dirs
    .
    cnn
)

set(include_dirs
    .
    include
    cnn
)

set(requires
    tiny_dsp
    tiny_math
)

idf_component_register(SRC_DIRS ${src_dirs} INCLUDE_DIRS ${include_dirs} REQUIRES ${requires})
