cmake_minimum_required(VERSION 3.25)
project(calibration)

find_package(Eigen3 REQUIRED)
find_package(Ceres REQUIRED)

add_executable(calibration calibration.cpp)
target_link_libraries(calibration PRIVATE Eigen3::Eigen Ceres::ceres optvec::optvec)
set_target_properties(calibration PROPERTIES
  RUNTIME_OUTPUT_DIRECTORIES ${CMAKE_BINARY_DIR}/calibration_example
)
