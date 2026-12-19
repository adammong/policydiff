cmake_minimum_required(VERSION 3.16)
project(policydiff_cpp_sdk LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(POLICYDIFF_ENABLE_ZLIB "Enable optional gzip (.pdrec.jsonl.gz) support via zlib" ON)

add_library(policydiff_sdk INTERFACE)
target_include_directories(policydiff_sdk INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(policydiff_example example.cpp)
target_link_libraries(policydiff_example PRIVATE policydiff_sdk)

if(MSVC)
    target_compile_options(policydiff_example PRIVATE /W4 /WX)
else()
    target_compile_options(policydiff_example PRIVATE -Wall -Wextra -Werror)
endif()

if(POLICYDIFF_ENABLE_ZLIB)
    find_package(ZLIB)
    if(ZLIB_FOUND)
        target_compile_definitions(policydiff_sdk INTERFACE POLICYDIFF_USE_ZLIB)
        target_link_libraries(policydiff_sdk INTERFACE ZLIB::ZLIB)
        message(STATUS "PolicyDiff C++ SDK: gzip support enabled (zlib ${ZLIB_VERSION_STRING})")
    else()
        message(STATUS "PolicyDiff C++ SDK: zlib not found, building without gzip support")
    endif()
endif()
