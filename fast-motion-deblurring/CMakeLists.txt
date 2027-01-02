cmake_minimum_required(VERSION 3.16)
project(fast_motion_deblurring CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)

add_executable(deblur src/main.cpp)
target_link_libraries(deblur PRIVATE ${OpenCV_LIBS})
