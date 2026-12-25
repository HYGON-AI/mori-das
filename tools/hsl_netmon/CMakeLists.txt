cmake_minimum_required(VERSION 3.16)
project(
  hsl_netmon
  VERSION 0.1.0
  LANGUAGES CXX)

# Standalone (cmake -S tools/hsl_netmon) or a subdirectory of mori, which builds it so the wheel
# can ship it; the options then stay private to these targets and the tests are left out.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(LINK_NETMON_STANDALONE ON)
else()
  set(LINK_NETMON_STANDALONE OFF)
endif()

option(HSL_NETMON_BUILD_TESTS "Build link recorder unit tests"
       ${LINK_NETMON_STANDALONE})
option(HSL_NETMON_WERROR "Treat warnings as errors" ${LINK_NETMON_STANDALONE})
option(HSL_NETMON_TSAN "Build with ThreadSanitizer" OFF)

find_package(Threads REQUIRED)

add_library(
  hsl_netmon_core STATIC
  src/gpu_metrics.cc
  src/http.cc
  src/import.cc
  src/rates.cc
  src/recorder.cc
  src/recording.cc
  src/topology.cc
  src/vm.cc)
target_include_directories(hsl_netmon_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(hsl_netmon_core PUBLIC cxx_std_17)
set_target_properties(hsl_netmon_core PROPERTIES CXX_EXTENSIONS OFF
                                                  POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(hsl_netmon_core
                           PUBLIC HSL_NETMON_VERSION="${PROJECT_VERSION}")
target_compile_options(hsl_netmon_core PRIVATE -Wall -Wextra)
if(HSL_NETMON_WERROR)
  target_compile_options(hsl_netmon_core PRIVATE -Werror)
endif()
target_link_libraries(hsl_netmon_core PUBLIC Threads::Threads)
if(HSL_NETMON_TSAN)
  target_compile_options(hsl_netmon_core PUBLIC -fsanitize=thread -g)
  target_link_options(hsl_netmon_core PUBLIC -fsanitize=thread)
endif()

add_executable(hsl-netmon src/main.cc)
target_compile_definitions(hsl_netmon_core PUBLIC LINK_RECORDER="hsl-netmon")
target_compile_options(hsl-netmon PRIVATE -Wall -Wextra)
if(HSL_NETMON_WERROR)
  target_compile_options(hsl-netmon PRIVATE -Werror)
endif()
target_link_libraries(hsl-netmon PRIVATE hsl_netmon_core)
# Only glibc stays dynamic, so the binary can be copied to other hosts.
if(NOT HSL_NETMON_TSAN)
  target_link_options(hsl-netmon PRIVATE -static-libstdc++ -static-libgcc)
endif()
# Never inherit a parent project's RPATH (e.g. ROCm).
set_target_properties(hsl-netmon PROPERTIES SKIP_BUILD_RPATH ON INSTALL_RPATH
                                                                 "")
install(TARGETS hsl-netmon RUNTIME DESTINATION bin)

if(HSL_NETMON_BUILD_TESTS)
  enable_testing()
  add_executable(hsl_netmon_tests tests/test_main.cc)
  target_compile_options(hsl_netmon_tests PRIVATE -Wall -Wextra)
  if(HSL_NETMON_WERROR)
    target_compile_options(hsl_netmon_tests PRIVATE -Werror)
  endif()
  target_link_libraries(hsl_netmon_tests PRIVATE hsl_netmon_core)
  target_compile_definitions(
    hsl_netmon_tests
    PRIVATE HSL_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
  add_test(NAME hsl_netmon_tests COMMAND hsl_netmon_tests)
endif()
