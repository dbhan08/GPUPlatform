#pragma once

#include <cuda.h>
#include <optix.h>

#include <vector>


#include "cameraBasis.h"
#include "launchParams.h"



class Renderer {
public:
    Renderer(
        OptixDeviceContext optixContext,
        unsigned int width,
        unsigned int height,
        const float3* vertices,
        unsigned int numVertices
    );

    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
    

    void updateCamera(const CameraBasis& basis);
    void render();
    void downloadFramebuffer(std::vector<float4>& pixels);

    CUdeviceptr framebuffer() const { return d_framebuffer_; }

private:
    void createModule();
    void buildAccel();
    void createProgramGroups();
    void createPipeline();
    void createSBT();
    void allocateBuffers();
   


    OptixDeviceContext optixContext_ = nullptr;

    OptixModule module_ = nullptr;
    OptixPipelineCompileOptions pipelineCompileOptions_ = {};

    OptixProgramGroup raygenProgramGroup_ = nullptr;
    OptixProgramGroup missProgramGroup_ = nullptr;

    OptixPipeline pipeline_ = nullptr;

    OptixShaderBindingTable sbt_ = {};

    CUdeviceptr d_vertices_ = 0;
    CUdeviceptr d_gasOutput_ = 0;

    OptixTraversableHandle gasHandle_ = 0;
    OptixProgramGroup hitgroupProgramGroup_ = nullptr;

    CUdeviceptr d_hitgroupRecord_ = 0;

    LaunchParams launchParams_ = {};

    CUdeviceptr d_launchParams_ = 0;
    CUdeviceptr d_framebuffer_ = 0;

    CUdeviceptr d_raygenRecord_ = 0;
    CUdeviceptr d_missRecord_ = 0;

    unsigned int width_ = 0;
    unsigned int height_ = 0;

    const float3* vertices_ = nullptr;
    unsigned int numVertices_ = 0;
};