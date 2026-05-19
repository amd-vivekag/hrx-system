# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# CTS test suite infrastructure for HAL drivers.
#
# Two functions:
#
# 1. iree_hal_cts_testdata() - Accepts compiler-era executable testdata calls.
#    Runtime-only builds do not compile MLIR testdata, so the function emits no
#    targets. Consumers use target existence to decide whether executable
#    payload tests can be compiled.
#
# 2. iree_hal_cts_test_suite() - Creates CTS test binaries for a driver,
#    linking against pre-built testdata libraries from iree_hal_cts_testdata().

# iree_hal_cts_testdata()
#
# Accepts an executable testdata declaration from Bazel-generated CMake.
# Runtime-only builds do not have the compiler pipeline needed to lower MLIR
# test inputs into backend executable payloads, so this function intentionally
# creates no targets. Generated CMake uses target existence checks around
# executable-dependent tests and benchmarks; creating an empty table would make
# those tests compile and then fail at runtime.
#
# Parameters:
#   FORMAT_NAME: Short name (e.g., "vmvx", "llvm_cpu", "cuda").
#   FORMAT_VARIANT_TOKEN: Optional token in FORMAT_STRING to replace per variant.
#   FORMAT_VARIANTS: Optional variant values. Each value registers
#     ${FORMAT_NAME}_${variant} while preserving the base target names.
#   TARGET_DEVICE: Accepted for compatibility with old compiler-backed calls.
#   IDENTIFIER: C identifier for the embedded data (e.g., "iree_cts_testdata_vmvx").
#   BACKEND_NAME: Backend name for CtsRegistry (e.g., "local_task").
#   FORMAT_STRING: C expression for the format (e.g., "vmvx-bytecode-fb").
#   TESTDATA_DIR: Accepted for compatibility with old compiler-backed calls.
#   FLAGS: Accepted for compatibility with old compiler-backed calls.
function(iree_hal_cts_testdata)
  if(NOT IREE_BUILD_TESTS)
    return()
  endif()
endfunction()

# iree_hal_cts_test_suite()
#
# Creates CTS test binaries for a HAL driver. Non-executable tests (buffer,
# command_buffer, core, file, queue) are always created. Executable-dependent
# tests (dispatch, executable) are created only if TESTDATA_LIBS are provided.
#
# Parameters:
#   BACKENDS_LIB: CMake target for the backends registration library.
#   TESTDATA_LIBS: Testdata library targets from iree_hal_cts_testdata().
#   NAME: Optional prefix for test binary names (e.g., "graph", "stream").
#   ARGS: Runtime arguments passed to all test binaries.
#   LABELS: Test labels for filtering.
#   RESOURCE_GROUP: Optional shared resource group. Tests sharing the same
#     resource group do not run concurrently under CTest.
function(iree_hal_cts_test_suite)
  cmake_parse_arguments(
    _RULE
    ""
    "BACKENDS_LIB;NAME;RESOURCE_GROUP"
    "TESTDATA_LIBS;ARGS;LABELS"
    ${ARGN}
  )

  if(NOT IREE_BUILD_TESTS)
    return()
  endif()

  if(NOT DEFINED _RULE_BACKENDS_LIB)
    message(SEND_ERROR "iree_hal_cts_test_suite requires BACKENDS_LIB")
  endif()

  # Build the name prefix: "name_" if set, "" otherwise.
  set(_PREFIX "")
  if(_RULE_NAME)
    set(_PREFIX "${_RULE_NAME}_")
  endif()

  set(_COMMON_DEPS
    ${_RULE_BACKENDS_LIB}
    iree::hal::cts::util::registry
    iree::hal::cts::util::test_base
    iree::testing::gtest
  )

  set(_TEST_MAIN
    "${PROJECT_SOURCE_DIR}/runtime/src/iree/hal/cts/util/test_main.cc"
  )

  # Build ARGS block for iree_cc_test.
  set(_ARGS_BLOCK "")
  if(_RULE_ARGS)
    set(_ARGS_BLOCK ARGS ${_RULE_ARGS})
  endif()

  set(_LABELS_BLOCK "")
  if(_RULE_LABELS)
    set(_LABELS_BLOCK LABELS ${_RULE_LABELS})
  endif()

  set(_RESOURCE_GROUP_BLOCK "")
  if(_RULE_RESOURCE_GROUP)
    set(_RESOURCE_GROUP_BLOCK RESOURCE_GROUP "${_RULE_RESOURCE_GROUP}")
  endif()

  # Non-executable test categories.
  foreach(_CATEGORY buffer command_buffer core file queue)
    iree_cc_test(
      NAME "${_PREFIX}${_CATEGORY}_tests"
      SRCS "${_TEST_MAIN}"
      DEPS
        ${_COMMON_DEPS}
        "iree::hal::cts::${_CATEGORY}::all_tests"
      ${_ARGS_BLOCK}
      ${_LABELS_BLOCK}
      ${_RESOURCE_GROUP_BLOCK}
    )
  endforeach()

  # Executable-dependent test categories require explicit registration
  # libraries. Runtime-only builds must not assume an in-tree compiler can
  # synthesize those payloads from MLIR inputs.
  if(_RULE_TESTDATA_LIBS)
    # Verify all testdata targets exist before wiring the executable suites.
    set(_TESTDATA_AVAILABLE TRUE)
    iree_package_ns(_TESTDATA_PACKAGE_NS)
    foreach(_LIB ${_RULE_TESTDATA_LIBS})
      string(REGEX REPLACE "^::" "${_TESTDATA_PACKAGE_NS}::" _FULL_LIB "${_LIB}")
      string(REPLACE "::" "_" _TARGET_NAME "${_FULL_LIB}")
      if(NOT TARGET "${_TARGET_NAME}")
        set(_TESTDATA_AVAILABLE FALSE)
        break()
      endif()
    endforeach()
  endif()

  if(_RULE_TESTDATA_LIBS AND _TESTDATA_AVAILABLE)
    set(_EXECUTABLE_SUITES
      "dispatch_tests\;iree::hal::cts::command_buffer::all_dispatch_tests"
      "executable_tests\;iree::hal::cts::core::all_executable_tests"
      "queue_dispatch_tests\;iree::hal::cts::queue::queue_dispatch_test"
    )
    foreach(_PAIR ${_EXECUTABLE_SUITES})
      list(GET _PAIR 0 _SUFFIX)
      list(GET _PAIR 1 _TEST_LIB)
      iree_cc_test(
        NAME "${_PREFIX}${_SUFFIX}"
        SRCS "${_TEST_MAIN}"
        DEPS
          ${_COMMON_DEPS}
          ${_RULE_TESTDATA_LIBS}
          ${_TEST_LIB}
        ${_ARGS_BLOCK}
        ${_LABELS_BLOCK}
        ${_RESOURCE_GROUP_BLOCK}
      )
    endforeach()
  endif()
endfunction()

# iree_hal_remote_cts_test_suite()
#
# Creates CTS test binaries for a concrete HAL backend wrapped by the remote
# loopback adapter. Concrete backend packages own optional driver deps,
# executable formats, and hardware labels; this wrapper only composes those
# registrations with the remote adapter and filters instantiation to the derived
# remote backend.
#
# Parameters:
#   SOURCE_BACKEND_NAME: Concrete backend name registered with CtsRegistry.
#   SOURCE_BACKENDS_LIB: CMake target for the concrete backend registration
#     library.
#   TESTDATA_LIBS: Testdata library targets from iree_hal_cts_testdata().
#   NAME: Prefix for generated remote test binary names.
#   ARGS: Runtime arguments passed to all test binaries.
#   LABELS: Test labels for filtering.
#   RESOURCE_GROUP: Optional shared resource group.
function(_iree_hal_remote_cts_defer_test_suite)
  cmake_parse_arguments(
    _RULE
    ""
    "SOURCE_BACKEND_NAME;SOURCE_BACKENDS_LIB;NAME;RESOURCE_GROUP"
    "TESTDATA_LIBS;ARGS;LABELS"
    ${ARGN}
  )

  get_property(
    _DEFERRED_COUNT GLOBAL PROPERTY IREE_HAL_REMOTE_CTS_DEFERRED_COUNT
  )
  if(NOT _DEFERRED_COUNT)
    set(_DEFERRED_COUNT 0)
  endif()
  math(EXPR _DEFERRED_INDEX "${_DEFERRED_COUNT} + 1")
  set_property(
    GLOBAL PROPERTY IREE_HAL_REMOTE_CTS_DEFERRED_COUNT
      "${_DEFERRED_INDEX}"
  )

  iree_package_ns(_DEFERRED_PACKAGE_NS)
  set(_SOURCE_BACKENDS_LIB "${_RULE_SOURCE_BACKENDS_LIB}")
  string(
    REGEX REPLACE "^::" "${_DEFERRED_PACKAGE_NS}::" _SOURCE_BACKENDS_LIB
    "${_SOURCE_BACKENDS_LIB}"
  )
  set(_TESTDATA_LIBS)
  foreach(_LIB ${_RULE_TESTDATA_LIBS})
    string(
      REGEX REPLACE "^::" "${_DEFERRED_PACKAGE_NS}::" _FULL_LIB "${_LIB}"
    )
    list(APPEND _TESTDATA_LIBS "${_FULL_LIB}")
  endforeach()

  set_property(
    GLOBAL PROPERTY
      "IREE_HAL_REMOTE_CTS_DEFERRED_${_DEFERRED_INDEX}_SOURCE_BACKEND_NAME"
      "${_RULE_SOURCE_BACKEND_NAME}"
  )
  set_property(
    GLOBAL PROPERTY
      "IREE_HAL_REMOTE_CTS_DEFERRED_${_DEFERRED_INDEX}_SOURCE_BACKENDS_LIB"
      "${_SOURCE_BACKENDS_LIB}"
  )
  set_property(
    GLOBAL PROPERTY "IREE_HAL_REMOTE_CTS_DEFERRED_${_DEFERRED_INDEX}_NAME"
      "${_RULE_NAME}"
  )
  set_property(
    GLOBAL PROPERTY
      "IREE_HAL_REMOTE_CTS_DEFERRED_${_DEFERRED_INDEX}_RESOURCE_GROUP"
      "${_RULE_RESOURCE_GROUP}"
  )
  set_property(
    GLOBAL PROPERTY
      "IREE_HAL_REMOTE_CTS_DEFERRED_${_DEFERRED_INDEX}_TESTDATA_LIBS"
      ${_TESTDATA_LIBS}
  )
  set_property(
    GLOBAL PROPERTY "IREE_HAL_REMOTE_CTS_DEFERRED_${_DEFERRED_INDEX}_ARGS"
      ${_RULE_ARGS}
  )
  set_property(
    GLOBAL PROPERTY "IREE_HAL_REMOTE_CTS_DEFERRED_${_DEFERRED_INDEX}_LABELS"
      ${_RULE_LABELS}
  )
endfunction()

function(_iree_hal_remote_cts_emit_test_suite)
  cmake_parse_arguments(
    _RULE
    ""
    "SOURCE_BACKEND_NAME;SOURCE_BACKENDS_LIB;NAME;RESOURCE_GROUP"
    "TESTDATA_LIBS;ARGS;LABELS"
    ${ARGN}
  )

  if(NOT DEFINED _RULE_SOURCE_BACKEND_NAME)
    message(SEND_ERROR
      "iree_hal_remote_cts_test_suite requires SOURCE_BACKEND_NAME")
  endif()
  if(NOT DEFINED _RULE_SOURCE_BACKENDS_LIB)
    message(SEND_ERROR
      "iree_hal_remote_cts_test_suite requires SOURCE_BACKENDS_LIB")
  endif()
  if(NOT DEFINED _RULE_NAME)
    message(SEND_ERROR "iree_hal_remote_cts_test_suite requires NAME")
  endif()

  set(_SOURCE_BACKENDS_LIB "${_RULE_SOURCE_BACKENDS_LIB}")
  if(_SOURCE_BACKENDS_LIB MATCHES "^::")
    iree_package_ns(_PACKAGE_NS)
    string(
      REGEX REPLACE "^::" "${_PACKAGE_NS}::" _SOURCE_BACKENDS_LIB
      "${_SOURCE_BACKENDS_LIB}"
    )
  endif()

  set(_ADAPTER_BACKENDS_LIB "${_RULE_NAME}_backends")
  iree_cc_library(
    NAME
      "${_ADAPTER_BACKENDS_LIB}"
    DEPS
      ${_SOURCE_BACKENDS_LIB}
      iree::hal::remote::cts::loopback_adapter
    TESTONLY
    ALWAYSLINK
    PUBLIC
  )

  set(_REMOTE_ARGS
    ${_RULE_ARGS}
    "--cts_backend_filter=remote_${_RULE_SOURCE_BACKEND_NAME}"
  )
  set(_REMOTE_LABELS
    ${_RULE_LABELS}
    "driver=remote"
    "wrapped-driver=${_RULE_SOURCE_BACKEND_NAME}"
  )

  iree_hal_cts_test_suite(
    BACKENDS_LIB
      "::${_ADAPTER_BACKENDS_LIB}"
    TESTDATA_LIBS
      ${_RULE_TESTDATA_LIBS}
    NAME
      "${_RULE_NAME}"
    ARGS
      ${_REMOTE_ARGS}
    LABELS
      ${_REMOTE_LABELS}
    RESOURCE_GROUP
      "${_RULE_RESOURCE_GROUP}"
  )
endfunction()

function(iree_hal_remote_cts_test_suite)
  if(NOT IREE_BUILD_TESTS)
    return()
  endif()

  if(NOT TARGET iree::hal::remote::cts::loopback_adapter)
    _iree_hal_remote_cts_defer_test_suite(${ARGN})
    return()
  endif()

  _iree_hal_remote_cts_emit_test_suite(${ARGN})
endfunction()

function(iree_hal_remote_cts_flush_deferred_suites)
  if(NOT IREE_BUILD_TESTS)
    return()
  endif()

  if(NOT TARGET iree::hal::remote::cts::loopback_adapter)
    message(SEND_ERROR
      "iree_hal_remote_cts_flush_deferred_suites requires "
      "iree::hal::remote::cts::loopback_adapter")
  endif()

  get_property(
    _DEFERRED_COUNT GLOBAL PROPERTY IREE_HAL_REMOTE_CTS_DEFERRED_COUNT
  )
  if(NOT _DEFERRED_COUNT)
    return()
  endif()

  foreach(_DEFERRED_INDEX RANGE 1 ${_DEFERRED_COUNT})
    get_property(
      _SOURCE_BACKEND_NAME GLOBAL PROPERTY
        "IREE_HAL_REMOTE_CTS_DEFERRED_${_DEFERRED_INDEX}_SOURCE_BACKEND_NAME"
    )
    get_property(
      _SOURCE_BACKENDS_LIB GLOBAL PROPERTY
        "IREE_HAL_REMOTE_CTS_DEFERRED_${_DEFERRED_INDEX}_SOURCE_BACKENDS_LIB"
    )
    get_property(
      _NAME GLOBAL PROPERTY
        "IREE_HAL_REMOTE_CTS_DEFERRED_${_DEFERRED_INDEX}_NAME"
    )
    get_property(
      _RESOURCE_GROUP GLOBAL PROPERTY
        "IREE_HAL_REMOTE_CTS_DEFERRED_${_DEFERRED_INDEX}_RESOURCE_GROUP"
    )
    get_property(
      _TESTDATA_LIBS GLOBAL PROPERTY
        "IREE_HAL_REMOTE_CTS_DEFERRED_${_DEFERRED_INDEX}_TESTDATA_LIBS"
    )
    get_property(
      _ARGS GLOBAL PROPERTY
        "IREE_HAL_REMOTE_CTS_DEFERRED_${_DEFERRED_INDEX}_ARGS"
    )
    get_property(
      _LABELS GLOBAL PROPERTY
        "IREE_HAL_REMOTE_CTS_DEFERRED_${_DEFERRED_INDEX}_LABELS"
    )
    set(_DEFERRED_NAME "${_NAME}_${_SOURCE_BACKEND_NAME}")
    _iree_hal_remote_cts_emit_test_suite(
      SOURCE_BACKEND_NAME
        "${_SOURCE_BACKEND_NAME}"
      SOURCE_BACKENDS_LIB
        "${_SOURCE_BACKENDS_LIB}"
      TESTDATA_LIBS
        ${_TESTDATA_LIBS}
      NAME
        "${_DEFERRED_NAME}"
      ARGS
        ${_ARGS}
      LABELS
        ${_LABELS}
      RESOURCE_GROUP
        "${_RESOURCE_GROUP}"
    )
  endforeach()

  set_property(GLOBAL PROPERTY IREE_HAL_REMOTE_CTS_DEFERRED_COUNT 0)
endfunction()
