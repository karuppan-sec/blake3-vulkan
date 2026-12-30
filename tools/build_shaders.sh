#!/bin/sh
# Rebuild every .spv file. Needs glslang-tools and spirv-tools.
# Usage: sh tools/build_shaders.sh   (from the repository root)
set -e
build() { # source, output, options
    glslangValidator -V --target-env vulkan1.1 $3 "src/$1.comp" -o "src/$2.spv"
    spirv-opt -O "src/$2.spv" -o "src/$2.spv"
    spirv-val --target-env vulkan1.1 "src/$2.spv"
}
build parents parents
build chunks chunks
build clock clock
build scalar scalar
build scalar scalar4 -DVEC4
build scalar noread "-DVEC4 -DNO_READ"
build scalar readonly "-DVEC4 -DREAD_ONLY"
python3 tools/gen_reads.py src/reads
