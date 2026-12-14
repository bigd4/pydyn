#include "step_graph.h"

namespace {
void check_support(cudaError_t result) {
    if(result==cudaErrorNotSupported) {
        cudaGetLastError();
        throw StepGraph::Unsupported{};
    }
    cuda_checked(result);
}
}

#if CUDART_VERSION >= 12040
namespace {
__global__ void enable_region(cudaGraphConditionalHandle handle, const int* flags, int count) {
    int failed=0;
    for(int i=0;i<count;++i)failed|=flags[i];
    cudaGraphSetConditional(handle,failed==0);
}
}
#endif

bool StepGraph::available() {
#if CUDART_VERSION >= 12040
    int driver=0;
    cuda_checked(cudaDriverGetVersion(&driver));
    return driver>=12040;
#else
    return false;
#endif
}

StepGraph::StepGraph() {cuda_checked(cudaGraphCreate(&graph,0));}
StepGraph::~StepGraph() {
    if(executable)cudaGraphExecDestroy(executable);
    if(graph)cudaGraphDestroy(graph);
}

void StepGraph::guard(int* flags,int count) {
#if CUDART_VERSION >= 12040
    cudaGraphConditionalHandle handle;
    check_support(cudaGraphConditionalHandleCreate(&handle,graph,0,0));
    cudaKernelNodeParams test{};
    test.func=reinterpret_cast<void*>(enable_region);
    test.gridDim=dim3(1);
    test.blockDim=dim3(1);
    void* args[]={&handle,&flags,&count};
    test.kernelParams=args;
    cudaGraphNode_t gate;
    cuda_checked(cudaGraphAddKernelNode(&gate,graph,previous?&previous:nullptr,previous?1:0,&test));
    cudaGraphNodeParams params{};
    params.type=cudaGraphNodeTypeConditional;
    params.conditional.type=cudaGraphCondTypeIf;
    params.conditional.handle=handle;
    params.conditional.size=1;
    check_support(cudaGraphAddNode(&previous,graph,&gate,1,&params));
    body=params.conditional.phGraph_out[0];
    tail=nullptr;
#else
    throw std::runtime_error("Conditional execution requires CUDA 12.4");
#endif
}

void StepGraph::append(cudaGraph_t child) {
    // Some captures (notably cudaMemcpyDefault) are unsafe to instantiate
    // inside a conditional child on otherwise compatible drivers. Accept only
    // kernel-only segments, and keep their original dependencies intact.
    size_t count=0;
    cuda_checked(cudaGraphGetNodes(child,nullptr,&count));
    std::vector<cudaGraphNode_t> nodes(count);
    cuda_checked(cudaGraphGetNodes(child,nodes.data(),&count));
    for(auto node:nodes) {
        cudaGraphNodeType type;
        cuda_checked(cudaGraphNodeGetType(node,&type));
        if(type!=cudaGraphNodeTypeKernel)throw Unsupported{};
    }
    cudaGraphNode_t node;
    check_support(cudaGraphAddChildGraphNode(&node,body,tail?&tail:nullptr,tail?1:0,child));
    tail=node;
}

void StepGraph::instantiate() {
    check_support(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0));
}

void StepGraph::launch(cudaStream_t stream) {
    // Child definitions are cloned into the graph. Their workspace lifetime
    // and cross-stream dependencies still belong to the original DeviceGraph.
    for(auto& owner:owners)owner->wait(stream);
    cuda_checked(cudaGraphLaunch(executable,stream));
    try {
        for(auto& owner:owners)owner->record(stream);
    } catch(...) {
        cudaStreamSynchronize(stream);
        throw;
    }
}
