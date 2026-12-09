# tools/vision/own/vk/embed_spv.cmake - one .spv as a C header: `alignas(16) static const unsigned char NAME_spv[]` and `NAME_spv_len`.
# Invoked by tools/vision/own/CMakeLists.txt with -DSPV=... -DHDR=... -DNAME=...
file(READ ${SPV} _bytes HEX)
string(LENGTH "${_bytes}" _nhex)
math(EXPR _len "${_nhex} / 2")
string(REGEX REPLACE "(..)" "0x\\1," _hexlist "${_bytes}")
file(WRITE ${HDR} "// generated from ${SPV} by tools/vision/own/vk/embed_spv.cmake - do not edit\n#pragma once\nalignas(16) static const unsigned char ${NAME}_spv[] = {${_hexlist}};\nstatic const unsigned int ${NAME}_spv_len = ${_len}u;\n")
