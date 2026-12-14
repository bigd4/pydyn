#pragma once
#include "graph.h"
#include <algorithm>
#include <vector>

// Assemble an ordered sequence of conditional regions. Each region can
// depend on more checks than its predecessor. A failed check leaves every
// subsequent writer disabled until the host has examined the status packet.
class StepGraph {
    cudaGraph_t graph=nullptr, body=nullptr;
    cudaGraphNode_t previous=nullptr, tail=nullptr;
    cudaGraphExec_t executable=nullptr;
    std::vector<std::shared_ptr<DeviceGraph>> owners;
    void append(cudaGraph_t child);
public:
    struct Unsupported {};
    static bool available();
    StepGraph();
    ~StepGraph();
    StepGraph(const StepGraph&)=delete;
    StepGraph& operator=(const StepGraph&)=delete;
    void guard(int* flags,int count);
    void append(const std::shared_ptr<DeviceGraph>& owner) {
        append(owner->definition());
        if(std::find(owners.begin(),owners.end(),owner)==owners.end())owners.push_back(owner);
    }
    // Capture only native launches. The callback may enqueue kernels on
    // this private stream but must never submit or mutate the trajectory.
    template<class F> void capture(cudaStream_t stream,F fn) {
        cudaGraph_t child=nullptr;
        cuda_checked(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        try {fn();}
        catch(...) {
            cudaStreamEndCapture(stream,&child);
            if(child)cudaGraphDestroy(child);
            throw;
        }
        cuda_checked(cudaStreamEndCapture(stream,&child));
        try {append(child);}
        catch(...) {cudaGraphDestroy(child);throw;}
        cuda_checked(cudaGraphDestroy(child));
    }
    void instantiate();
    void launch(cudaStream_t stream);
};
