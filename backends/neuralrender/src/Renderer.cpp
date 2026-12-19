#include "Renderer.h"
#include "errorCheck.h"
#include "sbtData.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cstdlib>
#include <climits>



struct __align__(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

struct __align__(OPTIX_SBT_RECORD_ALIGNMENT) HitgroupRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    HitgroupData data;
};
Renderer::Renderer(
    OptixDeviceContext optixContext,
    unsigned int width,
    unsigned int height,
    const MeshData& mesh
) {
    optixContext_ = optixContext;
    width_        = width;
    height_       = height;
    
    numVertices_ = mesh.vertices.size();
    numIndices_ = mesh.indices.size();


    if (numVertices_ == 0 || numIndices_ == 0 || numIndices_ % 3 != 0) {
        std::cerr << "Mesh must contain vertices and complete triangles\n";
        std::exit(1);
    }

    std::size_t vertexBytes = numVertices_ * sizeof(Vertex);
    std::size_t indexBytes = numIndices_ * sizeof(std::uint32_t);

    CU_CHECK(cuMemAlloc(&d_vertices_, vertexBytes));
    CU_CHECK(cuMemcpyHtoD(d_vertices_, mesh.vertices.data(), vertexBytes));

    CU_CHECK(cuMemAlloc(&d_indices_, indexBytes));
    CU_CHECK(cuMemcpyHtoD(d_indices_, mesh.indices.data(), indexBytes));

    allocateBuffers();
    // Sun uses the Phase 9 direction. Off by default so the area light's soft shadows show.
    launchParams_.sun.direction  = make_float3(0.0f, 0.6f, 0.8f);
    // To restore Phase 9 brightness, use this line instead (0.85 left out the 1/pi, so E = 0.85 * pi):
    // launchParams_.sun.irradiance = make_float3(2.67f, 2.67f, 2.67f);
    launchParams_.sun.irradiance = make_float3(0.0f, 0.0f, 0.0f);
    launchParams_.areaLight.corner = make_float3(-4.0f, 2.5f, -5.0f);
    launchParams_.areaLight.edge1  = make_float3( 2.0f, 0.0f,  0.0f); // Across X.
    launchParams_.areaLight.edge2  = make_float3( 0.0f, 0.0f,  2.0f); // Across Z.
    launchParams_.areaLight.radiance = make_float3(10.0f, 10.0f, 10.0f);
    setLightSamplesPerHit(1u);
    buildAccel(mesh);
    createModule();
    createProgramGroups();
    createPipeline();
    createSBT(mesh);
}

std::vector<char> load_optix_ir_module() {
    // Open the OptiX IR file as a binary stream and jump to the end
    std::ifstream ir_file(NEURALRENDER_OPTIX_IR, std::ios::binary | std::ios::ate);

    // Check if the file opened successfully
    if (!ir_file.is_open()) {
        std::cerr << "ERROR: Failed to open OptiX IR file at: " 
                  << NEURALRENDER_OPTIX_IR << std::endl;
        std::exit(1);
    }

    // Determine file size from the current stream position
    std::streamsize file_size = ir_file.tellg();

    // Seek back to the beginning of the file
    ir_file.seekg(0, std::ios::beg);

    // Allocate the buffer
    std::vector<char> optix_ir_buffer(file_size);

    // Read the data into the buffer
    if (!ir_file.read(optix_ir_buffer.data(), file_size)) {
        std::cerr << "ERROR: Failed to read OptiX IR file content." << std::endl;
        std::exit(1);
    }

    // Stream closes automatically via RAII, but closing explicitly is clean
    ir_file.close();

    return optix_ir_buffer;
}

Renderer::~Renderer() {
    if (d_framebuffer_)   CU_CHECK(cuMemFree(d_framebuffer_));
    if (d_normalBuffer_) CU_CHECK(cuMemFree(d_normalBuffer_));
    if (d_albedoBuffer_) CU_CHECK(cuMemFree(d_albedoBuffer_));
    if (d_depthBuffer_) CU_CHECK(cuMemFree(d_depthBuffer_));
    if (d_launchParams_)  CU_CHECK(cuMemFree(d_launchParams_));
    if (d_raygenRecord_)  CU_CHECK(cuMemFree(d_raygenRecord_));
    if (d_missRecord_)    CU_CHECK(cuMemFree(d_missRecord_));
    if (d_vertices_) CU_CHECK(cuMemFree(d_vertices_));
    if (d_gasOutput_) CU_CHECK(cuMemFree(d_gasOutput_));
    if (d_hitgroupRecord_) CU_CHECK(cuMemFree(d_hitgroupRecord_));
    if (d_indices_) CU_CHECK(cuMemFree(d_indices_));
    

    if (pipeline_)            OPTIX_CHECK(optixPipelineDestroy(pipeline_));
    if (raygenProgramGroup_)  OPTIX_CHECK(optixProgramGroupDestroy(raygenProgramGroup_));
    if (missProgramGroup_)    OPTIX_CHECK(optixProgramGroupDestroy(missProgramGroup_));
    if (shadowMissProgramGroup_) OPTIX_CHECK(optixProgramGroupDestroy(shadowMissProgramGroup_));
    if (hitgroupProgramGroup_) OPTIX_CHECK(optixProgramGroupDestroy(hitgroupProgramGroup_));
    if (shadowHitgroupProgramGroup_) OPTIX_CHECK(optixProgramGroupDestroy(shadowHitgroupProgramGroup_));
    if (module_)              OPTIX_CHECK(optixModuleDestroy(module_));
}


void Renderer::allocateBuffers() {
    const size_t framebufferSize = static_cast<size_t>(width_) * static_cast<size_t>(height_) * sizeof(float4);
    const size_t depthBytes = static_cast<size_t>(width_) * height_ * sizeof(float);

    CU_CHECK(cuMemAlloc(&d_framebuffer_, framebufferSize));
    CU_CHECK(cuMemAlloc(&d_launchParams_, sizeof(LaunchParams)));
    CU_CHECK(cuMemAlloc(&d_normalBuffer_, framebufferSize));
    CU_CHECK(cuMemAlloc(&d_albedoBuffer_, framebufferSize));
    CU_CHECK(cuMemAlloc(&d_depthBuffer_, depthBytes));
    launchParams_.width = width_;
    launchParams_.height = height_;
    launchParams_.frameIndex = 0;
    launchParams_.normalBuffer = (float4*)d_normalBuffer_;
    launchParams_.albedoBuffer = reinterpret_cast<float4*>(d_albedoBuffer_);
    launchParams_.depthBuffer = reinterpret_cast<float*>(d_depthBuffer_);
    launchParams_.frameBuffer = reinterpret_cast<float4*>(d_framebuffer_);


}

void Renderer::buildAccel(const MeshData& mesh) {

    std::size_t triangleCount = numIndices_ / 3;

    if (numVertices_ > UINT_MAX || triangleCount > UINT_MAX) {
        std::cerr << "Mesh counts are too large for OptiX\n";
        std::exit(1);
    }

    if (mesh.triangleSbtIndices.size() != triangleCount) {
        std::cerr << "Mesh must have one SBT row index per triangle\n";
        std::exit(1);
    }

    if (mesh.sbtMaterials.empty() ||
        mesh.sbtMaterials.size() > UINT_MAX / RAY_TYPE_COUNT) {
        std::cerr << "Mesh material row count is out of range\n";
        std::exit(1);
    }

    for (std::uint32_t row : mesh.triangleSbtIndices) {
        if (row >= mesh.sbtMaterials.size()) {
            std::cerr << "Triangle SBT row index is out of range\n";
            std::exit(1);
        }
    }

    const auto rowCount = static_cast<unsigned int>(mesh.sbtMaterials.size());
    const std::size_t offsetBytes =
        mesh.triangleSbtIndices.size() * sizeof(std::uint32_t);

    // Per-triangle SBT row; OptiX adds the ray-type offset from optixTrace().
    CUdeviceptr d_sbtOffsets = 0;
    CU_CHECK(cuMemAlloc(&d_sbtOffsets, offsetBytes));
    CU_CHECK(cuMemcpyHtoD(d_sbtOffsets, mesh.triangleSbtIndices.data(), offsetBytes));

    std::vector<unsigned int> triangleFlags(rowCount, OPTIX_GEOMETRY_FLAG_NONE);

    OptixBuildInput buildInput = {};
    buildInput.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;

    buildInput.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    buildInput.triangleArray.vertexStrideInBytes = sizeof(Vertex);
    buildInput.triangleArray.numVertices = unsigned(numVertices_);
    buildInput.triangleArray.vertexBuffers = &d_vertices_;
    buildInput.triangleArray.flags = triangleFlags.data();
    buildInput.triangleArray.numSbtRecords = rowCount;
    buildInput.triangleArray.sbtIndexOffsetBuffer = d_sbtOffsets;
    buildInput.triangleArray.sbtIndexOffsetSizeInBytes = sizeof(std::uint32_t);
    buildInput.triangleArray.sbtIndexOffsetStrideInBytes = sizeof(std::uint32_t);
    buildInput.triangleArray.indexBuffer = d_indices_;
    buildInput.triangleArray.numIndexTriplets = unsigned(triangleCount);
    buildInput.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    buildInput.triangleArray.indexStrideInBytes = 0;

    OptixAccelBuildOptions accelOptions = {};
    accelOptions.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    accelOptions.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes bufferSizes = {};

    OPTIX_CHECK(optixAccelComputeMemoryUsage(
        optixContext_,
        &accelOptions,
        &buildInput,
        1,
        &bufferSizes
    ));

    CUdeviceptr d_temp = 0;

    CU_CHECK(cuMemAlloc(
        &d_temp,
        bufferSizes.tempSizeInBytes
    ));

    CU_CHECK(cuMemAlloc(
        &d_gasOutput_,
        bufferSizes.outputSizeInBytes
    ));

    OPTIX_CHECK(optixAccelBuild(
        optixContext_,
        0,
        &accelOptions,
        &buildInput,
        1,
        d_temp,
        bufferSizes.tempSizeInBytes,
        d_gasOutput_,
        bufferSizes.outputSizeInBytes,
        &gasHandle_,
        nullptr,
        0
    ));

    CU_CHECK(cuStreamSynchronize(0));
    CU_CHECK(cuMemFree(d_temp));
    CU_CHECK(cuMemFree(d_sbtOffsets));

    launchParams_.traversable = gasHandle_;
}


void Renderer::createModule() {
    pipelineCompileOptions_ = {};
    pipelineCompileOptions_.usesMotionBlur                   = 0;
    pipelineCompileOptions_.traversableGraphFlags            = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pipelineCompileOptions_.numPayloadValues                 = 1;
    pipelineCompileOptions_.numAttributeValues               = 0;
    pipelineCompileOptions_.exceptionFlags                   = OPTIX_EXCEPTION_FLAG_NONE;
    pipelineCompileOptions_.pipelineLaunchParamsVariableName = "optixLaunchParams";
    pipelineCompileOptions_.usesPrimitiveTypeFlags           = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    OptixModuleCompileOptions moduleCompileOptions = {};
    moduleCompileOptions.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    moduleCompileOptions.optLevel         = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    moduleCompileOptions.debugLevel       = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;

    std::vector<char> optixIr = load_optix_ir_module();

    char   log[2048];
    size_t logSize = sizeof(log);

    OPTIX_CHECK(optixModuleCreate(
        optixContext_,
        &moduleCompileOptions,
        &pipelineCompileOptions_,
        optixIr.data(),
        optixIr.size(),
        log,
        &logSize,
        &module_
    ));

    if (logSize > 1) {
        std::cout << "OptiX module compile log:\n" << log << std::endl;
    }
}


void Renderer::createProgramGroups() {
    OptixProgramGroupOptions programGroupOptions = {};
    OptixProgramGroupDesc raygenDesc = {};
    raygenDesc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    raygenDesc.raygen.module = module_;
    raygenDesc.raygen.entryFunctionName = "__raygen__renderFrame";
    char log[2048] = {};
    size_t logSize = sizeof(log);

    OPTIX_CHECK(optixProgramGroupCreate(
        optixContext_,
        &raygenDesc,
        1,
        &programGroupOptions,
        log,
        &logSize,
        &raygenProgramGroup_
    ));

    if (logSize > 1) {
        std::cout << "Raygen program group log:\n" << log << std::endl;
    }

    OptixProgramGroupDesc hitgroupDesc = {};
    hitgroupDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hitgroupDesc.hitgroup.moduleCH = module_;
    hitgroupDesc.hitgroup.entryFunctionNameCH = "__closesthit__";

    logSize = sizeof(log);

    OPTIX_CHECK(optixProgramGroupCreate(
        optixContext_,
        &hitgroupDesc,
        1,
        &programGroupOptions,
        log,
        &logSize,
        &hitgroupProgramGroup_
    ));

    if (logSize > 1) {
        std::cout << "Hitgroup program group log:\n" << log << std::endl;
    }

    OptixProgramGroupDesc missDesc = {};
    missDesc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    missDesc.miss.module = module_;
    missDesc.miss.entryFunctionName = "__miss__radiance";

    logSize = sizeof(log);

    OPTIX_CHECK(optixProgramGroupCreate(
        optixContext_,
        &missDesc,
        1,
        &programGroupOptions,
        log,
        &logSize,
        &missProgramGroup_
    ));

    if (logSize > 1) {
        std::cout << "Miss program group log:\n" << log << std::endl;
    }

    OptixProgramGroupDesc shadowMissDesc = {};
    shadowMissDesc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    shadowMissDesc.miss.module = module_;
    shadowMissDesc.miss.entryFunctionName = "__miss__shadow";

    logSize = sizeof(log);

    OPTIX_CHECK(optixProgramGroupCreate(
        optixContext_,
        &shadowMissDesc,
        1,
        &programGroupOptions,
        log,
        &logSize,
        &shadowMissProgramGroup_
    ));

    if (logSize > 1) {
        std::cout << "Shadow Miss program group log:\n" << log << std::endl;
    }

    OptixProgramGroupDesc shadowHitgroupDesc = {};
    shadowHitgroupDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;

    logSize = sizeof(log);

    OPTIX_CHECK(optixProgramGroupCreate(
        optixContext_,
        &shadowHitgroupDesc,
        1,
        &programGroupOptions,
        log,
        &logSize,
        &shadowHitgroupProgramGroup_
    ));

    if (logSize > 1) {
        std::cout << "Shadow hitgroup program group log:\n"
                << log << std::endl;
    }




}


void Renderer::createPipeline() {
    OptixProgramGroup programGroups[] = {
        raygenProgramGroup_,
        hitgroupProgramGroup_,
        missProgramGroup_,
        shadowMissProgramGroup_,
        shadowHitgroupProgramGroup_
    };

    OptixPipelineLinkOptions linkOptions = {};
    linkOptions.maxTraceDepth = 2;

    char log[2048] = {};
    size_t logSize = sizeof(log);

    OPTIX_CHECK(optixPipelineCreate(
        optixContext_,
        &pipelineCompileOptions_,
        &linkOptions,
        programGroups,
        5,
        log,
        &logSize,
        &pipeline_
    ));
}


void Renderer::createSBT(const MeshData& mesh) {
    SbtRecord raygenRecord = {};
    SbtRecord missRecords[RAY_TYPE_COUNT] = {};

    // One [primary, shadow] pair per material row, in that order, so
    // record = row * RAY_TYPE_COUNT + rayType matches the optixTrace() offset/stride.
    std::vector<HitgroupRecord> hitgroupRecords(
        mesh.sbtMaterials.size() * RAY_TYPE_COUNT
    );

    OPTIX_CHECK(optixSbtRecordPackHeader(raygenProgramGroup_, &raygenRecord));
    OPTIX_CHECK(optixSbtRecordPackHeader(missProgramGroup_, &missRecords[RAY_TYPE_PRIMARY]));
    OPTIX_CHECK(optixSbtRecordPackHeader(shadowMissProgramGroup_, &missRecords[RAY_TYPE_SHADOW]));

    for (std::size_t row = 0; row < mesh.sbtMaterials.size(); ++row) {
        const std::size_t base = row * RAY_TYPE_COUNT;
        auto& primary = hitgroupRecords[base + RAY_TYPE_PRIMARY];
        auto& shadow  = hitgroupRecords[base + RAY_TYPE_SHADOW];

        OPTIX_CHECK(optixSbtRecordPackHeader(hitgroupProgramGroup_, &primary));
        OPTIX_CHECK(optixSbtRecordPackHeader(shadowHitgroupProgramGroup_, &shadow));

        // Every row shares the one GAS's buffers; the row only picks the material.
        primary.data.vertices = d_vertices_;
        primary.data.indices = d_indices_;
        primary.data.material = mesh.sbtMaterials[row];
    }

    const std::size_t hitgroupBytes = hitgroupRecords.size() * sizeof(HitgroupRecord);

    CU_CHECK(cuMemAlloc(&d_raygenRecord_, sizeof(raygenRecord)));
    CU_CHECK(cuMemAlloc(&d_missRecord_,sizeof(missRecords)));
    CU_CHECK(cuMemAlloc(&d_hitgroupRecord_, hitgroupBytes));
    CU_CHECK(cuMemcpyHtoD(d_raygenRecord_, &raygenRecord, sizeof(raygenRecord)));
    CU_CHECK(cuMemcpyHtoD(d_missRecord_,missRecords,sizeof(missRecords)));
    CU_CHECK(cuMemcpyHtoD(d_hitgroupRecord_, hitgroupRecords.data(), hitgroupBytes));

    sbt_.raygenRecord = d_raygenRecord_;

    sbt_.hitgroupRecordBase = d_hitgroupRecord_;
    sbt_.hitgroupRecordStrideInBytes = sizeof(HitgroupRecord);
    sbt_.hitgroupRecordCount = static_cast<unsigned int>(hitgroupRecords.size());

    sbt_.missRecordBase = d_missRecord_;
    sbt_.missRecordStrideInBytes = sizeof(SbtRecord);
    sbt_.missRecordCount = RAY_TYPE_COUNT;
}


void Renderer::updateCamera(const CameraBasis& basis) {
    launchParams_.camera = basis;
}

void Renderer::setDisplayMode(DisplayMode mode) {
    launchParams_.displayMode = mode;
}

void Renderer::setLightSamplesPerHit(unsigned int count) {
    launchParams_.lightSamplesPerHit = count > 0u ? count : 1u;
}
void Renderer::downloadFramebuffer(std::vector<float4>& pixels) {
    pixels.resize(static_cast<size_t>(width_) * height_);
    CU_CHECK(cuMemcpyDtoH(pixels.data(),d_framebuffer_, pixels.size() * sizeof(float4)));
}

void Renderer::downloadDepthBuffer(std::vector<float>& depths) {
    const size_t pixelCount = static_cast<size_t>(width_) * height_;
    depths.resize(pixelCount);

    CU_CHECK(cuMemcpyDtoH(depths.data(), d_depthBuffer_, pixelCount * sizeof(float)));
}


void Renderer::render() {
    CU_CHECK(cuMemcpyHtoD(d_launchParams_, &launchParams_, sizeof(LaunchParams)));
    OPTIX_CHECK(optixLaunch(pipeline_,0, d_launchParams_, sizeof(LaunchParams), &sbt_,width_,height_, 1));
    CU_CHECK(cuCtxSynchronize());
    ++launchParams_.frameIndex;
}
