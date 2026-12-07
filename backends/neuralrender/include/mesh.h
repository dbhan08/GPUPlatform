#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>
#include <string>

struct Vertex {
    float3 position;
    float3 normal;
};

struct MeshData {
    std::vector<Vertex> vertices;
    std::vector<std::uint32_t> indices; // Three vertex indices per triangle
};

MeshData loadObj(const std::string& path);