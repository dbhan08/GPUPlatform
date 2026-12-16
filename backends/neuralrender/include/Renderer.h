#pragma once

#include <cuda.h>
#include <optix.h>

#include <vector>

#include "mesh.h"
#include "cameraBasis.h"
#include <cstddef>
#include "launchParams.h"



class Renderer {
public:
    Renderer(
        OptixDeviceContext optixContext,
        unsigned int width,
        unsigned int height,
        const MeshData& mesh
    );

    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
    

    void updateCamera(const CameraBasis& basis);
    void setDisplayMode(DisplayMode mode);
    void setLightSamplesPerHit(unsigned int count);
    void render();
    void downloadFramebuffer(std::vector<float4>& pixels);
    void downloadDepthBuffer(std::vector<float>& depths);

    CUdeviceptr framebuffer() const { return d_framebuffer_; }
    

private:
    void createModule();
    void buildAccel(const MeshData& mesh);
    void createProgramGroups();
    void createPipeline();
    void createSBT(const MeshData& mesh);
    void allocateBuffers();


    CUdeviceptr d_indices_ = 0;
   


    OptixDeviceContext optixContext_ = nullptr;

    OptixModule module_ = nullptr;
    OptixPipelineCompileOptions pipelineCompileOptions_ = {};

    OptixProgramGroup raygenProgramGroup_ = nullptr;
    OptixProgramGroup hitgroupProgramGroup_ = nullptr;
    OptixProgramGroup shadowHitgroupProgramGroup_ = nullptr;
    OptixProgramGroup missProgramGroup_ = nullptr;
    OptixProgramGroup shadowMissProgramGroup_ = nullptr;

    OptixPipeline pipeline_ = nullptr;

    OptixShaderBindingTable sbt_ = {};

    CUdeviceptr d_vertices_ = 0;
    CUdeviceptr d_gasOutput_ = 0;

    OptixTraversableHandle gasHandle_ = 0;

    

    CUdeviceptr d_hitgroupRecord_ = 0;

    LaunchParams launchParams_ = {};

    CUdeviceptr d_launchParams_ = 0;
    CUdeviceptr d_framebuffer_ = 0;
    CUdeviceptr d_normalBuffer_ = 0;
    CUdeviceptr d_albedoBuffer_ = 0;
    CUdeviceptr d_depthBuffer_ = 0;

    CUdeviceptr d_raygenRecord_ = 0;
    CUdeviceptr d_missRecord_ = 0;

    unsigned int width_ = 0;
    unsigned int height_ = 0;

   
    std::size_t numVertices_ = 0;
    std::size_t numIndices_ = 0;
};