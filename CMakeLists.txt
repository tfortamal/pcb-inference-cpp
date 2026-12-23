cmake_minimum_required(VERSION 3.16)
project(pcb_inference CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui videoio)

# ONNX Runtime: Homebrew on macOS, or a release folder given with -DONNXRUNTIME_ROOT=...
find_path(ORT_INCLUDE onnxruntime/onnxruntime_cxx_api.h
          HINTS ${ONNXRUNTIME_ROOT}/include /opt/homebrew/include /usr/local/include)
find_library(ORT_LIB onnxruntime HINTS ${ONNXRUNTIME_ROOT}/lib /opt/homebrew/lib /usr/local/lib)
if(NOT ORT_INCLUDE OR NOT ORT_LIB)
  message(FATAL_ERROR "ONNX Runtime not found. Install it (brew install onnxruntime) or pass -DONNXRUNTIME_ROOT=")
endif()

# The detector and MQTT code as a library, shared by the app and the tests.
add_library(pcb_core src/detector.cpp src/mqtt.cpp)
target_include_directories(pcb_core PUBLIC include ${ORT_INCLUDE} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(pcb_core PUBLIC ${ORT_LIB} ${OpenCV_LIBS})
target_compile_options(pcb_core PRIVATE -Wall -Wextra)

add_executable(pcb_detect src/main.cpp)
target_link_libraries(pcb_detect PRIVATE pcb_core)

# Tests
find_package(GTest)
if(GTest_FOUND)
  enable_testing()
  add_executable(unit_tests tests/test_detector.cpp)
  target_link_libraries(unit_tests PRIVATE pcb_core GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(unit_tests DISCOVERY_TIMEOUT 120)
endif()
