cmake_minimum_required(VERSION 3.5)

project(s4r-nussinov-opencl)

set(TARGET out.opencl)
set(CMAKE_CXX_COMPILER g++)

add_executable(${TARGET}
    main.cpp
    nussinov_ts4r.cpp
)

target_compile_options(${TARGET} PRIVATE
    -std=c++1z
    -Wall -Wextra -Wno-ignored-attributes #-pedantic
    -Wno-unused-but-set-variable
    -Og
)

target_link_libraries(${TARGET} PRIVATE
    -lOpenCL
)
