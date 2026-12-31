cmake_minimum_required(VERSION 4.5)

project(bf_compiler LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
add_executable(bf)

target_sources(bf
    PRIVATE
        src/main.cpp
    PRIVATE
        FILE_SET CXX_MODULES FILES
            src/config.cppm
            src/ir.cppm
            src/codegen.cppm
            src/obj_loader.cppm
            src/toolchain.cppm
            src/ir_passes.cppm
            src/ir_preeval.cppm
            src/ir_types.cppm
            src/jit.cppm
            src/runtime.cppm
            src/runner.cppm
)

target_compile_options(bf PRIVATE
    -Wall
    -Wextra
    -Werror
    -Wpedantic
    -Wshadow
    -Wconversion
    -Wsign-conversion
)

if(UNIX AND NOT APPLE)
  target_link_libraries(bf PRIVATE ${CMAKE_DL_LIBS})
endif()
