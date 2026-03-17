# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

include(iree_third_party_helpers)

if(TARGET monocypher::monocypher)
  return()
endif()

iree_dependency_require_pinned_source_allowed("monocypher")
iree_populate_locked_fetch_content(monocypher MONOCYPHER_ROOT)

add_library(monocypher_monocypher STATIC
  "${MONOCYPHER_ROOT}/src/monocypher.c"
  "${MONOCYPHER_ROOT}/src/monocypher.h"
)
target_include_directories(monocypher_monocypher SYSTEM
  PUBLIC
    "$<BUILD_INTERFACE:${MONOCYPHER_ROOT}/src>"
)
add_library(monocypher::monocypher ALIAS monocypher_monocypher)
if(COMMAND iree_record_target_alias)
  iree_record_target_alias(monocypher::monocypher monocypher_monocypher)
endif()
