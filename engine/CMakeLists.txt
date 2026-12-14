cmake_minimum_required(VERSION 3.28)
project(fasttree_engine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(FT_THIRD_PARTY ${CMAKE_CURRENT_SOURCE_DIR}/third_party)

# WASM: native exceptions and 128-bit SIMD for every target, upstream included.
# Never -mrelaxed-simd.
# FT_THREADS builds the second module, fasttree-mt: the same code with OpenMP on
# Emscripten's pthreads. Browsers only run it on a cross-origin-isolated page
# (SharedArrayBuffer); the plain module stays the fallback everywhere else.
option(FT_THREADS "Build the threaded WASM module (OpenMP over pthreads)" OFF)
if(FT_THREADS AND NOT EMSCRIPTEN)
  message(FATAL_ERROR "FT_THREADS is only for the WASM build")
endif()
if(EMSCRIPTEN)
  set(FT_WASM_FLAGS "-fwasm-exceptions -msimd128")
  if(FT_THREADS)
    string(APPEND FT_WASM_FLAGS " -pthread")
  endif()
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${FT_WASM_FLAGS}")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${FT_WASM_FLAGS}")
else()
  # Native builds are the parity reference for the WASM build. WebAssembly has
  # no fused multiply-add (it would need relaxed SIMD, which we never enable),
  # but native clang fuses a*b+c by default on arm64 (-ffp-contract=on), which
  # moved LightGBM regression predictions by ~1e-7 and XGBoost by ~4e-6 versus
  # WASM. Turning contraction off makes native evaluate the same IEEE operations
  # the WASM build does (LightGBM then matches byte for byte).
  add_compile_options(-ffp-contract=off)
endif()

# ---- upstream libraries (pinned submodules, never edited) -------------------
if(FT_THREADS)
  # Emscripten ships LLVM's OpenMP runtime: -fopenmp compiles and links it.
  set(OpenMP_C_FLAGS "-fopenmp" CACHE STRING "" FORCE)
  set(OpenMP_CXX_FLAGS "-fopenmp" CACHE STRING "" FORCE)
  set(OpenMP_C_LIB_NAMES "" CACHE STRING "" FORCE)
  set(OpenMP_CXX_LIB_NAMES "" CACHE STRING "" FORCE)
  set(USE_OPENMP ON CACHE BOOL "" FORCE)
else()
  set(USE_OPENMP OFF CACHE BOOL "" FORCE)
endif()
set(BUILD_STATIC_LIB ON CACHE BOOL "" FORCE)
set(BUILD_CLI OFF CACHE BOOL "" FORCE)
# Keep libxgboost.a in the build dir instead of the submodule's lib/.
set(KEEP_BUILD_ARTIFACTS_IN_BINARY_DIR ON CACHE BOOL "" FORCE)

add_subdirectory(${FT_THIRD_PARTY}/xgboost xgboost EXCLUDE_FROM_ALL)
add_subdirectory(${FT_THIRD_PARTY}/lightgbm lightgbm EXCLUDE_FROM_ALL)
# XGBoost v3.4.2's include/xgboost/span.h calls std::terminate without including
# <exception>; Emscripten's libc++ does not pull it in transitively (fixed upstream
# after v3.4.2). Force-include it rather than edit the pinned source.
target_compile_options(objxgboost PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include exception>")
if(EMSCRIPTEN)
  # XGBoost v3.4.2 src/common/quantile.cc brace-initialises a size_t from a uint64
  # column count, an error on wasm32 where size_t is 32 bits (wasm memory caps
  # row counts far below 2^32, so the conversion is lossless in practice).
  target_compile_options(objxgboost PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wno-c++11-narrowing>")
endif()
# LightGBM writes its library into its source dir; keep each build's copy separate.
set_target_properties(_lightgbm PROPERTIES
  ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/lightgbm)

# LightGBM exposes no version call or header; its VERSION.txt is the source of truth.
file(STRINGS ${FT_THIRD_PARTY}/lightgbm/VERSION.txt FT_LIGHTGBM_VERSION LIMIT_COUNT 1)

# ---- shim -------------------------------------------------------------------
file(GLOB FT_SHIM_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc)
add_library(ftshim STATIC ${FT_SHIM_SOURCES})
target_include_directories(ftshim PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(ftshim PRIVATE FT_LIGHTGBM_VERSION="${FT_LIGHTGBM_VERSION}")
if(FT_THREADS)
  target_compile_options(ftshim PRIVATE -fopenmp)
endif()
target_link_libraries(ftshim PUBLIC xgboost dmlc _lightgbm nanoarrow_static)
target_include_directories(ftshim PUBLIC
  ${FT_THIRD_PARTY}/xgboost/include
  ${FT_THIRD_PARTY}/lightgbm/include)

# ---- WASM module --------------------------------------------------------------
if(EMSCRIPTEN)
  # Every ft_* function declared in src/ft_api.h, plus the allocator.
  set(FT_EXPORTED_FUNCTIONS
    _malloc
    _free
    _ft_last_error
    _ft_engine_version
    _ft_set_threads
    _ft_set_max_bin
    _ft_dataset_create
    _ft_dataset_create_rows
    _ft_dataset_set_weights
    _ft_dataset_free
    _ft_booster_create
    _ft_booster_set_valid
    _ft_booster_update
    _ft_booster_eval
    _ft_booster_num_outputs
    _ft_booster_predict
    _ft_booster_contrib
    _ft_booster_importance_gain
    _ft_booster_save
    _ft_booster_load
    _ft_booster_free
  )
  # wasmMemory: in the threaded module another thread may grow the heap, and the HEAP* views
  # above then keep showing the old size to the page until the module itself next looks. The
  # page makes its views from the memory whenever its size has changed (web/src/engine/engine.ts).
  set(FT_EXPORTED_RUNTIME_METHODS
    HEAPU8 HEAP32 HEAPF32 HEAPF64 wasmMemory UTF8ToString stringToNewUTF8 lengthBytesUTF8 ENV)
  list(JOIN FT_EXPORTED_FUNCTIONS "," FT_EXPORTED_FUNCTIONS_CSV)
  list(JOIN FT_EXPORTED_RUNTIME_METHODS "," FT_EXPORTED_RUNTIME_METHODS_CSV)

  add_executable(fasttree ${CMAKE_CURRENT_SOURCE_DIR}/src/ft_api.h)
  set_target_properties(fasttree PROPERTIES LINKER_LANGUAGE CXX SUFFIX ".js")
  if(FT_THREADS)
    set_target_properties(fasttree PROPERTIES OUTPUT_NAME fasttree-mt)
    # Every thread is started with the module (OpenMP waits on its team, so a
    # thread cannot be started later from a busy worker). The page says how many
    # in the module argument ftThreads; OMP_THREAD_LIMIT is set to the same count.
    target_link_options(fasttree PRIVATE
      -pthread
      -fopenmp
      "-sPTHREAD_POOL_SIZE=Module['ftThreads']||1"
      -sDEFAULT_PTHREAD_STACK_SIZE=2MB
      -Wno-pthreads-mem-growth
    )
  endif()
  target_link_libraries(fasttree PRIVATE ftshim)
  target_link_options(fasttree PRIVATE
    -fwasm-exceptions
    -msimd128
    -O3
    --no-entry
    -sMODULARIZE
    -sEXPORT_ES6
    -sENVIRONMENT=web,worker,node
    -sALLOW_MEMORY_GROWTH
    -sMAXIMUM_MEMORY=4GB
    "-sEXPORTED_RUNTIME_METHODS=${FT_EXPORTED_RUNTIME_METHODS_CSV}"
    "-sEXPORTED_FUNCTIONS=${FT_EXPORTED_FUNCTIONS_CSV}"
  )
endif()

# ---- parity test program (native, and a Node-runnable WASM program) ------------
add_executable(ft_parity ${CMAKE_CURRENT_SOURCE_DIR}/test/parity.cc)
target_link_libraries(ft_parity PRIVATE ftshim)
if(EMSCRIPTEN)
  # Same code-generation flags as the fasttree module, so the test exercises
  # the code the browser runs.
  set_target_properties(ft_parity PROPERTIES SUFFIX ".js")
  target_link_options(ft_parity PRIVATE
    -fwasm-exceptions
    -msimd128
    -O3
    -sENVIRONMENT=node
    -sALLOW_MEMORY_GROWTH
    -sMAXIMUM_MEMORY=4GB
  )
endif()
