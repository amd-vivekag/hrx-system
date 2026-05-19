# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""HAL CTS compatibility macros for the extracted runtime build.

This reduced repository does not contain the IREE compiler pipeline that the
monorepo used to lower CTS MLIR test inputs into executable flatbuffers.
"""

load(
    "//build_tools/amdgpu:selectors.bzl",
    "iree_amdgpu_exact_target_selector_config_settings",
    "iree_amdgpu_target_label_fragment",
)
load("//build_tools/amdgpu:target_map.bzl", "IREE_AMDGPU_EXACT_TARGETS")
load("//runtime/build_tools/bazel:cc.bzl", "iree_runtime_cc_library")
load("//runtime/build_tools/bazel:hal_cts.bzl", "iree_runtime_hal_cts_test_suite")

def _camel_case(snake_str):
    result = ""
    for part in snake_str.split("_"):
        result += part.capitalize()
    return result

def _empty_testdata_impl(ctx):
    guard = "%s_H_" % ctx.attr.identifier.upper()
    header = "\n".join([
        "#ifndef %s" % guard,
        "#define %s" % guard,
        "#include <stddef.h>",
        "#if defined(__cplusplus)",
        "extern \"C\" {",
        "#endif",
        "#ifndef IREE_FILE_TOC",
        "#define IREE_FILE_TOC",
        "typedef struct iree_file_toc_t {",
        "  const char* name;",
        "  const char* data;",
        "  size_t size;",
        "} iree_file_toc_t;",
        "#endif",
        "const iree_file_toc_t* %s_create(void);" % ctx.attr.identifier,
        "static inline size_t %s_size(void) { return 0; }" % ctx.attr.identifier,
        "#if defined(__cplusplus)",
        "}  // extern \"C\"",
        "#endif",
        "#endif  // %s" % guard,
        "",
    ])
    source = "\n".join([
        "#include \"%s\"" % ctx.outputs.h.basename,
        "static const iree_file_toc_t kEmptyToc[] = {{NULL, NULL, 0}};",
        "const iree_file_toc_t* %s_create(void) { return kEmptyToc; }" % ctx.attr.identifier,
        "",
    ])
    ctx.actions.write(ctx.outputs.h, header)
    ctx.actions.write(ctx.outputs.c, source)
    return [DefaultInfo(files = depset([ctx.outputs.h, ctx.outputs.c]))]

_empty_testdata = rule(
    implementation = _empty_testdata_impl,
    attrs = {
        "c": attr.output(mandatory = True),
        "h": attr.output(mandatory = True),
        "identifier": attr.string(mandatory = True),
    },
)

def _registration_impl(ctx):
    ctx.actions.expand_template(
        template = ctx.file.template,
        output = ctx.outputs.out,
        substitutions = ctx.attr.substitutions,
    )
    return [DefaultInfo(files = depset([ctx.outputs.out]))]

_registration = rule(
    implementation = _registration_impl,
    attrs = {
        "out": attr.output(mandatory = True),
        "substitutions": attr.string_dict(),
        "template": attr.label(mandatory = True, allow_single_file = True),
    },
)

def _generate_registration(
        name,
        header,
        format_name,
        format_string,
        identifier,
        backend_name,
        testonly):
    registration = "%s.cc" % name
    _registration(
        name = "%s_gen" % name,
        template = "//runtime/src/iree/hal/cts/util:testdata_format.cc.tpl",
        out = registration,
        substitutions = {
            "{BACKEND_NAME}": backend_name,
            "{FORMAT_FUNC_NAME}": _camel_case(format_name),
            "{FORMAT_NAME}": format_name,
            "{FORMAT_STRING}": format_string,
            "{FORMAT_VAR_NAME}": "%s_format" % format_name,
            "{HEADER_PATH}": "%s/%s" % (native.package_name(), header),
            "{IDENTIFIER}": identifier,
        },
        testonly = testonly,
    )
    return registration

def iree_hal_cts_testdata(
        format_name,
        target_device,
        identifier,
        backend_name,
        format_string,
        testdata,
        flags = [],
        flag_values = {},
        cmake_format_variant_values = [],
        data = [],
        testonly = True,
        **kwargs):
    """Creates an empty runtime CTS testdata library for a backend format.

    Args:
      format_name: Short name used for generated target names.
      target_device: Compiler target device accepted for API compatibility.
      identifier: C identifier used for the generated empty TOC symbols.
      backend_name: CTS backend name registered for this testdata format.
      format_string: C expression used for the executable format string.
      testdata: Compiler input source label accepted for API compatibility.
      flags: Compiler flags accepted for API compatibility.
      flag_values: Compiler flag placeholders accepted for API compatibility.
      cmake_format_variant_values: Optional CMake format variant placeholders.
      data: Additional compiler inputs accepted for API compatibility.
      testonly: Whether generated targets are test-only.
      **kwargs: Common Bazel attributes forwarded to generated libraries.

    Returns:
      Label of the generated testdata registration library.
    """
    if not target_device:
        fail("iree_hal_cts_testdata: target_device is required")
    if not testdata:
        fail("iree_hal_cts_testdata: testdata is required")
    if flags == None or flag_values == None or data == None:
        fail("iree_hal_cts_testdata: flags, flag_values, and data must be lists or dicts")
    testdata_name = "testdata_%s" % format_name
    header = "%s.h" % testdata_name
    source = "%s.c" % testdata_name

    _empty_testdata(
        name = "%s_gen" % testdata_name,
        c = source,
        h = header,
        identifier = identifier,
        testonly = testonly,
    )

    iree_runtime_cc_library(
        name = testdata_name,
        srcs = [source],
        hdrs = [header],
        testonly = testonly,
        **kwargs
    )

    variant_placeholders = cmake_format_variant_values
    if len(variant_placeholders) > 1:
        fail("iree_hal_cts_testdata supports one CMake format variant value")

    if variant_placeholders:
        variant_placeholder = variant_placeholders[0]
        variant_flag = flag_values.get(variant_placeholder)
        if not variant_flag:
            fail("cmake_format_variant_values requires matching flag_values")

        requested = iree_amdgpu_exact_target_selector_config_settings(
            name = "%s_exact_target" % testdata_name,
            flag = variant_flag,
        )
        registration_srcs = []
        variant_token = "{%s}" % variant_placeholder
        for exact_target in IREE_AMDGPU_EXACT_TARGETS:
            target_fragment = iree_amdgpu_target_label_fragment(exact_target)
            registration = _generate_registration(
                name = "%s_%s_registration" % (testdata_name, target_fragment),
                header = header,
                format_name = "%s_%s" % (format_name, target_fragment),
                format_string = format_string.replace(variant_token, exact_target),
                identifier = identifier,
                backend_name = backend_name,
                testonly = testonly,
            )
            registration_srcs = registration_srcs + select({
                requested[exact_target]: [registration],
                "//conditions:default": [],
            })
    else:
        registration_srcs = [_generate_registration(
            name = "%s_registration" % testdata_name,
            header = header,
            format_name = format_name,
            format_string = format_string,
            identifier = identifier,
            backend_name = backend_name,
            testonly = testonly,
        )]

    iree_runtime_cc_library(
        name = "%s_lib" % testdata_name,
        srcs = registration_srcs,
        deps = [
            ":%s" % testdata_name,
            "//runtime/src/iree/hal/cts/util:registry",
        ],
        testonly = testonly,
        alwayslink = True,
    )
    return ":%s_lib" % testdata_name

def iree_hal_cts_test_suite(
        backends_lib,
        executable_formats = {},
        testdata_libs = [],
        testdata = None,
        flag_values = {},
        name = "",
        args = [],
        resource_group = None,
        tags = [],
        testonly = True,
        **kwargs):
    """Generates runtime CTS tests and optional testdata registration stubs.

    Args:
      backends_lib: Driver backend registration library.
      executable_formats: Optional compiler-backed format descriptions.
      testdata_libs: Prebuilt executable payload registration libraries.
      testdata: Compiler input source label used for format registration stubs.
      flag_values: Compiler flag placeholders forwarded to testdata stubs.
      name: Optional prefix for generated test targets.
      args: Runtime arguments passed to generated tests.
      resource_group: Resource group used to serialize generated tests.
      tags: Tags applied to generated tests.
      testonly: Whether generated targets are test-only.
      **kwargs: Common Bazel attributes forwarded to generated targets.
    """
    if executable_formats and not testdata:
        fail("iree_hal_cts_test_suite: testdata is required when executable_formats is provided")

    for format_name, config in executable_formats.items():
        iree_hal_cts_testdata(
            format_name = format_name,
            target_device = config["target_device"],
            identifier = config["identifier"],
            backend_name = config["backend_name"],
            format_string = config["format_string"],
            testdata = testdata,
            flags = config.get("flags", []),
            flag_values = flag_values,
            cmake_format_variant_values = config.get("cmake_format_variant_values", []),
            testonly = testonly,
            **kwargs
        )

    iree_runtime_hal_cts_test_suite(
        backends = backends_lib,
        testdata_libs = testdata_libs,
        name = name,
        args = args,
        resource_group = resource_group,
        tags = tags,
        testonly = testonly,
        **kwargs
    )

def iree_hal_remote_cts_test_suite(
        source_backend_name,
        source_backends_lib,
        executable_formats = {},
        testdata_libs = [],
        testdata = None,
        flag_values = {},
        name = "remote",
        args = [],
        resource_group = None,
        tags = [],
        testonly = True,
        **kwargs):
    """Generates remote-loopback CTS tests for a concrete HAL backend.

    Args:
      source_backend_name: Concrete backend name wrapped by remote loopback.
      source_backends_lib: Concrete backend registration library.
      executable_formats: Optional compiler-backed format descriptions.
      testdata_libs: Prebuilt executable payload registration libraries.
      testdata: Compiler input source label used for format registration stubs.
      flag_values: Compiler flag placeholders forwarded to testdata stubs.
      name: Prefix for generated remote test targets.
      args: Runtime arguments passed to generated tests.
      resource_group: Resource group used to serialize generated tests.
      tags: Tags applied to generated tests.
      testonly: Whether generated targets are test-only.
      **kwargs: Common Bazel attributes forwarded to generated targets.
    """
    if not name:
        fail("iree_hal_remote_cts_test_suite: name must be non-empty")

    adapter_backends_lib = "%s_backends" % name
    iree_runtime_cc_library(
        name = adapter_backends_lib,
        testonly = testonly,
        deps = [
            source_backends_lib,
            "//runtime/src/iree/hal/remote/cts:loopback_adapter",
        ],
        alwayslink = True,
    )

    remote_backend_name = "remote_%s" % source_backend_name
    remote_args = list(args) + [
        "--cts_backend_filter=%s" % remote_backend_name,
    ]
    remote_tags = list(tags) + [
        "driver=remote",
        "wrapped-driver=%s" % source_backend_name,
    ]

    iree_hal_cts_test_suite(
        backends_lib = ":%s" % adapter_backends_lib,
        executable_formats = executable_formats,
        testdata_libs = testdata_libs,
        testdata = testdata,
        flag_values = flag_values,
        name = name,
        args = remote_args,
        resource_group = resource_group,
        tags = remote_tags,
        testonly = testonly,
        **kwargs
    )
