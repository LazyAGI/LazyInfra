cmake_minimum_required(VERSION 3.20)
project(costmodel LANGUAGES CXX)

option(COSTMODEL_PYTHON "Build pybind11 module" OFF)
if(COSTMODEL_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  foreach(package IN ITEMS nlohmann_json boost_headers)
    execute_process(COMMAND "${Python_EXECUTABLE}" -c "import ${package} as p; print(p.get_include())"
                    OUTPUT_VARIABLE ${package}_INCLUDE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
                    COMMAND_ERROR_IS_FATAL ANY)
  endforeach()
else()
  find_path(nlohmann_json_INCLUDE_DIR nlohmann/json.hpp REQUIRED)
  find_path(boost_headers_INCLUDE_DIR boost/multiprecision/cpp_int.hpp REQUIRED)
endif()

file(GLOB_RECURSE core RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" CONFIGURE_DEPENDS native/*.cpp)
list(FILTER core EXCLUDE REGEX "/bindings/")
# Optional backends can be added to an existing build. Compilers do not record
# missing __has_include probes as dependencies, so track the header set explicitly.
file(GLOB_RECURSE headers RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" CONFIGURE_DEPENDS native/*.hpp)
set(backend_manifest "${CMAKE_CURRENT_BINARY_DIR}/backend-headers.txt")
file(CONFIGURE OUTPUT "${backend_manifest}" CONTENT "@headers@" @ONLY)
set_source_files_properties(native/predict.cpp native/bindings/module.cpp
                            PROPERTIES OBJECT_DEPENDS "${backend_manifest}")
find_package(Threads REQUIRED)
add_library(costmodel STATIC ${core})
target_link_libraries(costmodel PUBLIC Threads::Threads)
set_target_properties(costmodel PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(costmodel PUBLIC cxx_std_20)
target_include_directories(costmodel PUBLIC native)
target_include_directories(costmodel SYSTEM PUBLIC "${nlohmann_json_INCLUDE_DIR}" "${boost_headers_INCLUDE_DIR}")
# Make the JSON specializations visible before first use in the library, its
# bindings and downstream C++ targets, including users of <nlohmann/json.hpp>.
target_precompile_headers(costmodel PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/native/common/json.hpp>")

if(COSTMODEL_PYTHON)
  file(GLOB bindings CONFIGURE_DEPENDS native/bindings/*.cpp)
  pybind11_add_module(native NO_EXTRAS ${bindings})
  target_link_libraries(native PRIVATE costmodel)
  # All bindings must see the same shared-handle caster, also in builds without PCH.
  set_property(SOURCE ${bindings} APPEND PROPERTY COMPILE_OPTIONS
               "-include${CMAKE_CURRENT_SOURCE_DIR}/native/bindings/handles.hpp")
  set_source_files_properties(native/bindings/predict.cpp PROPERTIES OBJECT_DEPENDS "${backend_manifest}")
  install(TARGETS native DESTINATION costmodel)
endif()

include(CTest)
if(BUILD_TESTING)
  file(GLOB native_tests CONFIGURE_DEPENDS tests/*.cpp)
  foreach(source IN LISTS native_tests)
    get_filename_component(test "${source}" NAME_WE)
    add_executable(${test}_test "${source}")
    target_link_libraries(${test}_test PRIVATE costmodel)
    add_test(NAME ${test} COMMAND ${test}_test)
    set_tests_properties(${test} PROPERTIES TIMEOUT 150)
  endforeach()
endif()
