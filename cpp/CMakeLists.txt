# C++ A* core, its C++ tests, and (when built by pip via scikit-build-core) the Python module martianmap_astar.
# Python module:  uv pip install ./cpp    (see pyproject.toml here)
# C++ tests:
#   cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build && ctest --test-dir cpp/build
# Extra-checked test builds (use a separate build dir, e.g. cpp/build-check):
#   -DASTAR_CHECKED=ON   UBSan in trap mode + libstdc++ bounds assertions; needs no extra packages.
#   -DASTAR_SANITIZE=ON  full AddressSanitizer + UBSan; on Fedora needs `sudo dnf install libasan libubsan`.
cmake_minimum_required(VERSION 3.20)
project(martianmap_astar LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)  # the static core is linked into the Python extension

option(ASTAR_CHECKED "Build with trapping UBSan and libstdc++ assertions (no runtime libraries needed)" OFF)
option(ASTAR_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

add_library(astar STATIC astar.cpp)
target_include_directories(astar PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(astar PRIVATE -Wall -Wextra -Wpedantic -Wconversion)

if(SKBUILD)
  # pip build: only the extension module (scikit-build-core puts nanobind on CMAKE_PREFIX_PATH)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(martianmap_astar NB_STATIC bindings.cpp)
  target_link_libraries(martianmap_astar PRIVATE astar)
  install(TARGETS martianmap_astar LIBRARY DESTINATION .)
  return()
endif()

# Plain CMake build: the C++ tests
add_executable(test_astar test_astar.cpp)
target_link_libraries(test_astar PRIVATE astar)
target_compile_options(test_astar PRIVATE -Wall -Wextra)

if(ASTAR_CHECKED)
  foreach(t astar test_astar)
    target_compile_options(${t} PRIVATE -fsanitize=undefined -fsanitize-trap=all -fstack-protector-strong)
    target_compile_definitions(${t} PRIVATE _GLIBCXX_ASSERTIONS)
  endforeach()
endif()

if(ASTAR_SANITIZE)
  foreach(t astar test_astar)
    target_compile_options(${t} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(${t} PRIVATE -fsanitize=address,undefined)
  endforeach()
endif()

enable_testing()
add_test(NAME test_astar COMMAND test_astar)
