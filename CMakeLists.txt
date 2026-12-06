cmake_minimum_required(VERSION 3.16)
project(usim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Optimisation that matters for numerics: no fast-math, ever. It reorders
# floating-point operations and silently breaks the conservation tests.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -fno-fast-math)
elseif(MSVC)
  add_compile_options(/W4 /fp:precise)
endif()

add_library(usim INTERFACE)
target_include_directories(usim INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# JSON scenes need nlohmann/json. Without it the build still works and only
# .cfg scenes are readable.
find_package(nlohmann_json QUIET)
if(nlohmann_json_FOUND)
  target_link_libraries(usim INTERFACE nlohmann_json::nlohmann_json)
  target_compile_definitions(usim INTERFACE USIM_HAVE_NLOHMANN_JSON=1)
  message(STATUS "usim: nlohmann/json found, JSON scenes enabled")
else()
  message(STATUS "usim: nlohmann/json not found, .cfg scenes only "
                 "(sudo apt install nlohmann-json3-dev)")
endif()

add_executable(usim_sim apps/usim_sim.cpp)
target_link_libraries(usim_sim PRIVATE usim)

enable_testing()
add_executable(usim_tests tests/test_main.cpp)
target_link_libraries(usim_tests PRIVATE usim)
add_test(NAME physics COMMAND usim_tests)
