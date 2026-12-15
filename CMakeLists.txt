cmake_minimum_required(VERSION 3.20)
project(jxvgpu_kernels VERSION 0.5.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(JXVGPU_BUILD_TESTS "Build standalone C++ C ABI tests" ON)
option(JXVGPU_ENABLE_SANITIZERS "Enable ASan/UBSan where supported" OFF)

add_library(jxvgpu_kernels STATIC
    cpp/src/abi_runtime.cpp
    cpp/kernels/kernels_scalar.cpp
    cpp/kernels/kernels_avx2.cpp
    cpp/kernels/kernels_avx512.cpp
    cpp/kernels/kernels_neon.cpp
)

target_include_directories(jxvgpu_kernels
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
)

if(MSVC)
    target_compile_options(jxvgpu_kernels PRIVATE /W4 /WX /permissive- /EHsc)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
        set_source_files_properties(cpp/kernels/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        set_source_files_properties(cpp/kernels/kernels_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    endif()
    if(JXVGPU_ENABLE_SANITIZERS)
        target_compile_options(jxvgpu_kernels PRIVATE /fsanitize=address)
    endif()
else()
    target_compile_options(jxvgpu_kernels PRIVATE -Wall -Wextra -Wpedantic -Werror)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
        set_source_files_properties(cpp/kernels/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
        set_source_files_properties(cpp/kernels/kernels_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mf16c")
    endif()
    if(JXVGPU_ENABLE_SANITIZERS)
        target_compile_options(jxvgpu_kernels PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(jxvgpu_kernels PUBLIC -fsanitize=address,undefined)
    endif()
endif()

if(JXVGPU_BUILD_TESTS)
    enable_testing()
    add_executable(jxvgpu_abi_tests cpp/tests/test_abi.cpp)
    target_link_libraries(jxvgpu_abi_tests PRIVATE jxvgpu_kernels)
    if(MSVC)
        target_compile_options(jxvgpu_abi_tests PRIVATE /W4 /WX /permissive- /EHsc)
    else()
        target_compile_options(jxvgpu_abi_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
        if(JXVGPU_ENABLE_SANITIZERS)
            target_compile_options(jxvgpu_abi_tests PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        endif()
    endif()
    add_test(NAME jxvgpu_abi_tests COMMAND jxvgpu_abi_tests)
endif()
