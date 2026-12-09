#pragma once

#include <cuda_runtime.h>
#include "vertex.h"
#include "sbtData.h"

#include <cstdint>
#include <vector>
#include <string>


struct MeshData {
    std::vector<Vertex> vertices;
    std::vector<std::uint32_t> indices; // Three vertex indices per triangle
    std::vector<std::uint32_t> triangleSbtIndices; // One SBT row index per triangle
    std::vector<Material> sbtMaterials;            // One material per SBT row
};

MeshData loadObj(const std::string& path);