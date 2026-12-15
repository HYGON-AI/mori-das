# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# Embed the AOT module so wheel users need no standalone executable/source path.
file(READ "${INPUT}" contents HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," contents "${contents}")
file(WRITE "${OUTPUT}" "// Generated; do not edit.\nnamespace mori::application::topology_detail {\nalignas(16) static const unsigned char image[] = {${contents}};\nconst void* ProbeImage() { return image; }\n}\n")
