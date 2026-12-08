cmake_minimum_required(VERSION 3.23)
project(optvec VERSION 1.0.0 LANGUAGES CXX)

add_library(optvec INTERFACE)
add_library(optvec::optvec ALIAS optvec)
target_compile_features(optvec INTERFACE cxx_std_20)
find_package(Eigen3 REQUIRED)

option(BUILD_EXAMPLES "Build examples" OFF)
if (BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
option(USE_OPENMP "Use OpenMP parallelism" ON)
if(USE_OPENMP)
  find_package(OpenMP COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(optvec INTERFACE OpenMP::OpenMP_CXX)
  endif()
endif()
target_link_libraries(optvec INTERFACE Eigen3::Eigen)

include(GNUInstallDirs)
target_sources(optvec INTERFACE
  FILE_SET HEADERS
  TYPE HEADERS
  BASE_DIRS include
  FILES include/optvec/cospricing.hpp
    include/optvec/blackscholes.hpp
    include/optvec/mertonjd.hpp
    include/optvec/heston.hpp
    include/optvec/bates.hpp
    include/optvec/detail.hpp
)
install(TARGETS optvec
  EXPORT optvecTargets
  FILE_SET HEADERS
)
install(EXPORT optvecTargets
  FILE optvecTargets.cmake
  NAMESPACE optvec::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/optvec
)

include(CMakePackageConfigHelpers)
configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/Config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/optvecConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_DATADIR}/cmake/optvec
)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/optvecConfigVersion.cmake
  COMPATIBILITY SameMajorVersion
  ARCH_INDEPENDENT
)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/optvecConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/optvecConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_DATADIR}/cmake/optvec
)
