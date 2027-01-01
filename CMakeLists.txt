cmake_minimum_required(VERSION 3.21)
project(keel_matfile VERSION 1.1.0 LANGUAGES CXX)

option(KEEL_MATFILE_NO_EXCEPTIONS_RTTI "Compile keel_matfile without C++ exceptions and RTTI" OFF)
option(KEEL_MATFILE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in keel_matfile" ${PROJECT_IS_TOP_LEVEL})
option(KEEL_MATFILE_BUILD_TESTS "Build keel_matfile unit tests and header purity checks" ${PROJECT_IS_TOP_LEVEL})

if(NOT TARGET keel::keel)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../keel/CMakeLists.txt")
        if(KEEL_MATFILE_NO_EXCEPTIONS_RTTI)
            set(KEEL_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
        endif()
        set(KEEL_BUILD_TESTS OFF)
        set(KEEL_BUILD_BENCHMARKS OFF)
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../keel" "${CMAKE_CURRENT_BINARY_DIR}/_sib_keel" EXCLUDE_FROM_ALL)
    else()
        find_package(keel QUIET CONFIG)
    endif()
endif()
if(NOT TARGET keel::keel)
    include(FetchContent)
    if(KEEL_MATFILE_NO_EXCEPTIONS_RTTI)
        set(KEEL_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        main
    )
    FetchContent_MakeAvailable(keel)
endif()

if(NOT TARGET keel::compress)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../compress/CMakeLists.txt")
        if(KEEL_MATFILE_NO_EXCEPTIONS_RTTI)
            set(KEEL_COMPRESS_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
        endif()
        set(KEEL_COMPRESS_BUILD_TESTS OFF)
        set(KEEL_COMPRESS_BUILD_BENCHMARKS OFF)
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../compress" "${CMAKE_CURRENT_BINARY_DIR}/_sib_compress" EXCLUDE_FROM_ALL)
    else()
        find_package(keel_compress QUIET CONFIG)
        if(TARGET keel::keel_compress AND NOT TARGET keel::compress)
            add_library(keel::compress ALIAS keel::keel_compress)
        endif()
    endif()
endif()
if(NOT TARGET keel::compress)
    include(FetchContent)
    if(KEEL_MATFILE_NO_EXCEPTIONS_RTTI)
        set(KEEL_COMPRESS_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel_compress
        GIT_REPOSITORY https://github.com/keelcpp/compress.git
        GIT_TAG        main
    )
    FetchContent_MakeAvailable(keel_compress)
endif()

if(NOT TARGET keel::hdf5)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../hdf5/CMakeLists.txt")
        if(KEEL_MATFILE_NO_EXCEPTIONS_RTTI)
            set(KEEL_HDF5_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
        endif()
        set(KEEL_HDF5_BUILD_TESTS OFF)
        set(KEEL_HDF5_BUILD_BENCHMARKS OFF)
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../hdf5" "${CMAKE_CURRENT_BINARY_DIR}/_sib_hdf5" EXCLUDE_FROM_ALL)
    else()
        find_package(keel_hdf5 QUIET CONFIG)
        if(TARGET keel::keel_hdf5 AND NOT TARGET keel::hdf5)
            add_library(keel::hdf5 ALIAS keel::keel_hdf5)
        endif()
    endif()
endif()
if(NOT TARGET keel::hdf5)
    include(FetchContent)
    if(KEEL_MATFILE_NO_EXCEPTIONS_RTTI)
        set(KEEL_HDF5_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    set(KEEL_HDF5_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        keel_hdf5
        GIT_REPOSITORY https://github.com/keelcpp/hdf5.git
        GIT_TAG        main
    )
    FetchContent_MakeAvailable(keel_hdf5)
endif()

add_library(keel_matfile STATIC
    src/mat.cpp
    src/mat_mcos.cpp
    src/mat_v73.cpp
)
add_library(keel::matfile ALIAS keel_matfile)

target_link_libraries(keel_matfile
    PUBLIC keel::keel
    PRIVATE keel::compress keel::hdf5
)

target_compile_features(keel_matfile PUBLIC cxx_std_20)
set_target_properties(keel_matfile PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(keel_matfile PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(MSVC)
    if(KEEL_MATFILE_NO_EXCEPTIONS_RTTI)
        string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        string(REGEX REPLACE "/GR" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        target_compile_options(keel_matfile PUBLIC /EHs-c- /GR-)
        target_compile_definitions(keel_matfile PUBLIC _HAS_EXCEPTIONS=0)
    endif()
else()
    if(KEEL_MATFILE_NO_EXCEPTIONS_RTTI)
        target_compile_options(keel_matfile PUBLIC -fno-exceptions -fno-rtti)
    endif()
endif()

if(KEEL_MATFILE_BUILD_TESTS)
    enable_testing()
endif()

keel_enforce_guidelines(keel_matfile
    SCOPE ALL
    BAN_STL ON
    BAN_RAW_INTS ALL
    BAN_RAW_FLOATS ALL
    BAN_ARITHMETIC_STATIC_CAST ALL
    ALLOW_STDEXCEPT OFF
    HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
    SCAN_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
    STANDALONE_HEADERS ${KEEL_MATFILE_BUILD_TESTS}
    TEST_NAME test_guidelines_headers
    WARNINGS ON
    WARNINGS_AS_ERRORS ${KEEL_MATFILE_WARNINGS_AS_ERRORS}
)

include(CMakePackageConfigHelpers)
install(TARGETS keel_matfile EXPORT keel_matfileTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/keel DESTINATION include)
install(EXPORT keel_matfileTargets
    FILE keel_matfileTargets.cmake
    NAMESPACE keel::
    DESTINATION lib/cmake/keel_matfile
)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/keel_matfileConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/keel_matfileConfig.cmake"
    INSTALL_DESTINATION lib/cmake/keel_matfile
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/keel_matfileConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/keel_matfileConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/keel_matfileConfigVersion.cmake"
    DESTINATION lib/cmake/keel_matfile
)

if(KEEL_MATFILE_BUILD_TESTS)
    add_executable(test_matfile tests/test_matfile.cpp)
    target_link_libraries(test_matfile PRIVATE keel::matfile)
    keel_enforce_guidelines(test_matfile
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        BAN_ARITHMETIC_STATIC_CAST ALL
        ALLOW_STDEXCEPT OFF
        WARNINGS ON
        WARNINGS_AS_ERRORS ${KEEL_MATFILE_WARNINGS_AS_ERRORS}
    )
    add_test(NAME test_matfile COMMAND test_matfile)

    get_target_property(KEEL_CORE_INC_DIRS keel::keel INTERFACE_INCLUDE_DIRECTORIES)
    set(KEEL_CORE_INC_CLEAN "")
    foreach(IDIR IN LISTS KEEL_CORE_INC_DIRS)
        string(REGEX REPLACE "\\$<BUILD_INTERFACE:([^>]+)>" "\\1" IDIR_STRIPPED "${IDIR}")
        if(NOT IDIR_STRIPPED MATCHES "\\$<INSTALL_INTERFACE:" AND EXISTS "${IDIR_STRIPPED}")
            list(APPEND KEEL_CORE_INC_CLEAN "${IDIR_STRIPPED}")
        endif()
    endforeach()
    string(REPLACE ";" "|" KEEL_DEP_INC_JOINED "${KEEL_CORE_INC_CLEAN}")
    string(REPLACE ";" "|" KEEL_STD_INC_JOINED "${CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES}")

    add_test(
        NAME test_header_purity
        COMMAND ${CMAKE_COMMAND}
            "-DKEEL_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-DKEEL_DEP_INC_DIRS=${KEEL_DEP_INC_JOINED}"
            "-DCOMPILER_PATH=${CMAKE_CXX_COMPILER}"
            "-DCOMPILER_ID=${CMAKE_CXX_COMPILER_ID}"
            "-DSTD_INC_DIRS=${KEEL_STD_INC_JOINED}"
            "-DCMAKE_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckHeaderPurity.cmake"
    )
endif()
