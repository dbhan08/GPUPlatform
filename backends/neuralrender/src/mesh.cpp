#include "mesh.h"

#include <tiny_obj_loader.h>

#include <cstddef>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <utility>

namespace {

struct CornerHash {
    std::size_t operator()(const std::pair<int, int>& key) const {
        const auto positionHash = std::hash<int>{}(key.first);
        const auto normalHash = std::hash<int>{}(key.second);
        return positionHash ^ (normalHash << 1);
    }
};

} // namespace

MeshData loadObj(const std::string& path) {
    const auto fail = [&path](const std::string& message) {
        std::cerr << "OBJ load failed (" << path << "): " << message << '\n';
        std::exit(1);
    };

    tinyobj::ObjReaderConfig config;
    config.triangulate = true;

    tinyobj::ObjReader reader;
    if (!reader.ParseFromFile(path, config)) {
        fail(reader.Error());
    }

    // Non-fatal issues, e.g. a missing .mtl file (shapes fall back to the default albedo).
    if (!reader.Warning().empty()) {
        std::cerr << "OBJ load warning (" << path << "): " << reader.Warning() << '\n';
    }

    const auto& attrib = reader.GetAttrib();
    const auto& materials = reader.GetMaterials();
    const std::size_t positionCount = attrib.vertices.size() / 3;
    const std::size_t normalCount = attrib.normals.size() / 3;

    MeshData mesh;
    std::unordered_map<std::pair<int, int>, std::uint32_t, CornerHash>
        vertexByCorner;

    for (const auto& shape : reader.GetShapes()) {
        const auto& corners = shape.mesh.indices;
        if (shape.mesh.num_face_vertices.empty()) {
            continue;
        }

        const auto& faceMaterials = shape.mesh.material_ids;
        const auto& faceSizes = shape.mesh.num_face_vertices;

        if (!faceMaterials.empty() && faceMaterials.size() != faceSizes.size()) {
            fail("face/material count mismatch in shape '" + shape.name + "'");
        }

        // One SBT row per (shape, material) pair. Rows are reused within a
        // shape and never shared across shapes.
        std::unordered_map<int, std::uint32_t> rowByMaterial;
        std::size_t offset = 0;

        for (std::size_t face = 0; face < faceSizes.size(); ++face) {
            if (faceSizes[face] != 3 || corners.size() - offset < 3) {
                fail("expected three corners per face after triangulation");
            }

            const int materialId = faceMaterials.empty() ? -1 : faceMaterials[face];
            auto row = rowByMaterial.find(materialId);

            if (row == rowByMaterial.end()) {
                Material material{};
                material.albedo = make_float3(0.0f, 0.5f, 1.0f);  // Default for an unassigned face.

                if (materialId >= 0) {
                    if (static_cast<std::size_t>(materialId) >= materials.size()) {
                        fail("invalid material index in shape '" + shape.name + "'");
                    }
                    const auto& kd = materials[materialId].diffuse;
                    material.albedo = make_float3(kd[0], kd[1], kd[2]);
                }

                if (mesh.sbtMaterials.size() >=
                    std::numeric_limits<std::uint32_t>::max()) {
                    fail("too many material rows");
                }

                const auto newRow =
                    static_cast<std::uint32_t>(mesh.sbtMaterials.size());
                mesh.sbtMaterials.push_back(material);
                row = rowByMaterial.emplace(materialId, newRow).first;
            }

            for (unsigned int i = 0; i < 3; ++i) {
                const auto& corner = corners[offset + i];
                const int positionIndex = corner.vertex_index;
                const int normalIndex = corner.normal_index;

                if (positionIndex < 0 ||
                    static_cast<std::size_t>(positionIndex) >= positionCount) {
                    fail("face corner has an invalid position index");
                }

                if (normalIndex < 0 ||
                    static_cast<std::size_t>(normalIndex) >= normalCount) {
                    fail("every face corner must have a valid normal");
                }

                const std::pair<int, int> key{positionIndex, normalIndex};
                const auto existing = vertexByCorner.find(key);

                if (existing != vertexByCorner.end()) {
                    mesh.indices.push_back(existing->second);
                    continue;
                }

                if (mesh.vertices.size() >=
                    std::numeric_limits<std::uint32_t>::max()) {
                    fail("too many vertices for 32-bit mesh data");
                }

                const std::size_t p = static_cast<std::size_t>(positionIndex) * 3;
                const std::size_t n = static_cast<std::size_t>(normalIndex) * 3;
                const auto newIndex =
                    static_cast<std::uint32_t>(mesh.vertices.size());

                mesh.vertices.push_back({
                    make_float3(attrib.vertices[p],
                                attrib.vertices[p + 1],
                                attrib.vertices[p + 2]),
                    make_float3(attrib.normals[n],
                                attrib.normals[n + 1],
                                attrib.normals[n + 2])
                });

                vertexByCorner.emplace(key, newIndex);
                mesh.indices.push_back(newIndex);
            }

            offset += 3;
            mesh.triangleSbtIndices.push_back(row->second);
        }

        if (offset != corners.size()) {
            fail("face counts do not match the corner list");
        }
    }

    if (mesh.indices.empty()) {
        fail("file contains no triangles");
    }

    std::cout << "Loaded " << path << " with "
              << mesh.vertices.size() << " vertices and "
              << mesh.indices.size() / 3 << " triangles, "
              << mesh.sbtMaterials.size() << " material rows\n";

    return mesh;
}