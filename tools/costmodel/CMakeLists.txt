cmake_minimum_required(VERSION 3.20)
project(costmodel LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME MATCHES "^(Linux|Darwin)$")
  message(FATAL_ERROR "CostModel requires Linux or macOS, got ${CMAKE_SYSTEM_NAME}")
endif()

option(COSTMODEL_PYTHON "Build pybind11 module" OFF)
if(COSTMODEL_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 3 CONFIG REQUIRED)
  foreach(package IN ITEMS nlohmann_json boost_headers)
    execute_process(COMMAND "${Python_EXECUTABLE}" -c "import ${package} as p; print(p.get_include())"
                    OUTPUT_VARIABLE ${package}_INCLUDE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
                    COMMAND_ERROR_IS_FATAL ANY)
  endforeach()
else()
  find_path(nlohmann_json_INCLUDE_DIR nlohmann/json.hpp REQUIRED)
  find_path(boost_headers_INCLUDE_DIR boost/multiprecision/cpp_int.hpp REQUIRED)
endif()
if(NOT EXISTS "${boost_headers_INCLUDE_DIR}/boost/intrusive/set.hpp")
  message(FATAL_ERROR "CostModel requires Boost.Intrusive under boost_headers_INCLUDE_DIR")
endif()

find_package(Threads REQUIRED)
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
function(costmodel_check_host)
  cmake_push_check_state(RESET)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_REQUIRED_LIBRARIES Threads::Threads)
  check_cxx_source_compiles([=[
    #include <atomic>
    #include <cstdint>
    #include <fcntl.h>
    #include <pthread.h>
    #include <source_location>
    #include <sys/file.h>
    #include <sys/mman.h>
    #include <unistd.h>
    #ifdef __APPLE__
    #include <malloc/malloc.h>
    #else
    #include <malloc.h>
    #endif
    int main() {
      static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free);
      static_assert(std::source_location::current().line() > 0);
      pthread_attr_t attr;
      pthread_attr_init(&attr);
      size_t size;
      pthread_attr_getguardsize(&attr, &size);
      pthread_attr_getstacksize(&attr, &size);
      pthread_attr_destroy(&attr);
      int fd = open(".", O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
      struct flock lock{};
      fcntl(fd, F_SETLK, &lock);
      fcntl(fd, F_GETLK, &lock);
      flock(fd, LOCK_EX);
      void* p = mmap(nullptr, 1, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
      munmap(p, 1);
      #ifdef __APPLE__
      return malloc_size(nullptr) + malloc_good_size(16);
      #else
      return malloc_usable_size(nullptr);
      #endif
    }
  ]=] COSTMODEL_HOST_API)
  cmake_pop_check_state()
  if(NOT COSTMODEL_HOST_API)
    message(FATAL_ERROR "CostModel requires C++20 with lock-free 64-bit atomic_ref, pthreads, mmap, fcntl/flock and allocator size queries")
  endif()
endfunction()
costmodel_check_host()

# Missing __has_include probes are absent from compiler dependency files.
# Track only the optional headers used by each translation unit.
function(costmodel_backends source)
  file(GLOB headers CONFIGURE_DEPENDS ${ARGN})
  set(manifest "${CMAKE_CURRENT_BINARY_DIR}/${source}.backends")
  file(CONFIGURE OUTPUT "${manifest}" CONTENT "@headers@" @ONLY)
  set_property(SOURCE "${source}" APPEND PROPERTY OBJECT_DEPENDS "${manifest}")
endfunction()
file(GLOB driver_header CONFIGURE_DEPENDS native/driver.hpp)
if(driver_header)
  costmodel_backends(native/predict.cpp
    native/compiler/rank.hpp native/planning/planner.hpp native/planning/dispatch.hpp
    native/simulation/engine.hpp native/simulation/scoring.hpp native/bindings/rank.hpp)
endif()

file(GLOB_RECURSE core RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" CONFIGURE_DEPENDS native/*.cpp)
list(FILTER core EXCLUDE REGEX "/bindings/")
add_library(costmodel STATIC ${core})
target_link_libraries(costmodel PUBLIC Threads::Threads)
set_target_properties(costmodel PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(costmodel PUBLIC cxx_std_20)
target_include_directories(costmodel PUBLIC native)
target_include_directories(costmodel SYSTEM PUBLIC "${nlohmann_json_INCLUDE_DIR}" "${boost_headers_INCLUDE_DIR}")
target_precompile_headers(costmodel PRIVATE native/common/json.hpp)

if(COSTMODEL_PYTHON)
  file(GLOB bindings CONFIGURE_DEPENDS native/bindings/*.cpp)
  pybind11_add_module(native NO_EXTRAS ${bindings})
  target_link_libraries(native PRIVATE costmodel)
  target_precompile_headers(native PRIVATE native/common/json.hpp)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Keep new/delete paired with our ledger even when the host loaded libstdc++ first.
    target_link_options(native PRIVATE "LINKER:-Bsymbolic-functions")
  endif()
  # All bindings must see the same shared-handle caster, also in builds without PCH.
  file(GLOB handle_header CONFIGURE_DEPENDS native/bindings/handles.hpp)
  if(handle_header)
    set_property(SOURCE ${bindings} APPEND PROPERTY COMPILE_OPTIONS "-include${handle_header}")
  endif()
  costmodel_backends(native/bindings/module.cpp
    native/bindings/rank.hpp native/bindings/sim.hpp native/bindings/sched.hpp
    native/bindings/search.hpp native/bindings/eval.hpp native/bindings/cal.hpp)
  costmodel_backends(native/bindings/predict.cpp native/bindings/eval.hpp)
  install(TARGETS native DESTINATION costmodel)
endif()

include(CTest)
if(BUILD_TESTING)
  file(GLOB native_tests CONFIGURE_DEPENDS tests/*.cpp)
  foreach(source IN LISTS native_tests)
    get_filename_component(test "${source}" NAME_WE)
    set(target "${test}_test")
    if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
      set(target "costmodel_${target}")
      set(test "costmodel.${test}")
    endif()
    add_executable(${target} "${source}")
    target_link_libraries(${target} PRIVATE costmodel)
    add_test(NAME ${test} COMMAND ${target})
    set_tests_properties(${test} PROPERTIES TIMEOUT 150)
  endforeach()
endif()
