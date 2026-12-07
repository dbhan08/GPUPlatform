#pragma once

#include <cuda_runtime.h>
#include "vertex.h"

#include <cstdint>
#include <vector>
#include <string>


struct MeshData {
    std::vector<Vertex> vertices;
    std::vector<std::uint32_t> indices; // Three vertex indices per triangle
};

MeshData loadObj(const std::string& path);