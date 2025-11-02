cmake_minimum_required(VERSION 3.10)

project(s4r-nussinov)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenMP REQUIRED)

add_executable(${PROJECT_NAME}
    main.cpp
    nussinov_4r.cpp
    nussinov.cpp
    nussinov_s4r.cpp
    nussinov_s.cpp
    par_nussinov_s4r.cpp
    traco_nussinov_s4r.cpp
)

target_compile_options(${PROJECT_NAME} PRIVATE
    -Wall -Wextra -pedantic
    ${OpenMP_CXX_FLAGS}
    -Og
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    ${OpenMP_CXX_FLAGS}
)
