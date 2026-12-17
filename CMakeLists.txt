cmake_minimum_required(VERSION 3.16)
project(DifferentialPrivacyAlgorithms LANGUAGES C CXX)

# C++ Standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)

# Fetch Abseil before Protobuf so both share the same pinned version.
FetchContent_Declare(
  abseil-cpp
  GIT_REPOSITORY https://github.com/abseil/abseil-cpp.git
  GIT_TAG        20260817.0
)
FetchContent_MakeAvailable(abseil-cpp)

# Fetch Protobuf
set(protobuf_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(protobuf_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  protobuf
  GIT_REPOSITORY https://github.com/protocolbuffers/protobuf.git
  GIT_TAG        v36.2
)
FetchContent_MakeAvailable(protobuf)
include(${protobuf_SOURCE_DIR}/cmake/protobuf-generate.cmake)

# Include directories for the project
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

set(PROTO_FILES
  proto/summary.proto
  proto/data.proto
  proto/confidence-interval.proto
  proto/numerical-mechanism.proto
)
message(STATUS ${PROTO_FILES})

# Generate C++ sources and headers from .proto files
set(Protobuf_IMPORT_DIRS "${protobuf_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}")
add_library(dp_protos)
protobuf_generate(TARGET dp_protos
                  PROTOS ${PROTO_FILES}
                  IMPORT_DIRS ${Protobuf_IMPORT_DIRS}
                  PROTOC_OUT_DIR ${CMAKE_CURRENT_BINARY_DIR})

# Add a library for the generated protobuf files
target_include_directories(dp_protos PUBLIC ${CMAKE_CURRENT_BINARY_DIR} "${CMAKE_CURRENT_BINARY_DIR}/.." ..)
target_link_libraries(dp_protos
    PUBLIC
        protobuf::libprotobuf
)

# Add cc subdirectories
add_subdirectory(cc)
