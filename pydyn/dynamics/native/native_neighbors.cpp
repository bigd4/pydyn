#include "native_neighbors.h"
#include <cstring>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>
namespace py=pybind11;

namespace {
// Sufficient condition for a finite, right-handed, well-conditioned cell.
// Positive row dominance keeps the determinant positive along the path from
// the diagonal to this matrix. For the largest component of any vector x,
// |(Hx)_i| >= gap * ||x||_inf, so cond_2(H) <= 3 * norm_inf(H) / gap.
// Keep generous margins for rounding and exponent range. All other cells
// take the original determinant and SVD checks. The inverse is unchanged.
bool certified_cell(const double* h) {
    double norm=0.,gap=std::numeric_limits<double>::infinity();
    for(int i=0;i<3;++i) {
        const double* row=h+3*i;
        const double off=std::abs(row[(i+1)%3])+std::abs(row[(i+2)%3]);
        norm=std::max(norm,row[i]+off);
        gap=std::min(gap,row[i]-off);
    }
    return gap>1.e-8 && norm<1.e8 && gap>1.e-5*norm;
}

// For a positive diagonal box the perpendicular heights are the edge
// lengths. Only certify a strict pass far from the rounding boundary.
// The original inverse and height calculation still owns every rebuild.
bool wide_diagonal(const torch::Tensor& box, double limit) {
    if(!box.is_contiguous() || !(limit>1.e-8))return false;
    const auto* p=box.data_ptr<double>();
    for(int k=0;k<9;++k) {
        if(k%4) {if(p[k]!=0.)return false;}
        else if(!(p[k]>limit*(1.+1.e-10) && p[k]<1.e8))return false;
    }
    return true;
}
}

void NativeNeighbors::launch_motion(const Tensor& packet) {
    // An affine policy (including small/multiple-image cells) must evaluate
    // the original deformation after validating this box on the host.
    const bool corners=cell_policy==0 && reference_single_image;
    launch(has_kernel("resident_motion")?"resident_motion":"hotpp_motion",unsigned((std::max<int64_t>(n,9)+127)/128),128,0,n,
           r.data_ptr(),h.data_ptr(),validated_cell.device.data_ptr(),ref_r.data_ptr(),
           ref_h.data_ptr(),corners?ref_wind.data_ptr():nullptr,packet.data_ptr());
}

NativeNeighbors::MotionPacket NativeNeighbors::decode_motion(const Tensor& result,const Tensor& packet) {
    const double* data=result.data_ptr<double>();
    if(data[9])throw std::invalid_argument("Geometry must be finite");
    ++motion_packets;
    return {result,packet.narrow(0,0,9).view({3,3}),
            data[11],data[10]==0.};
}

std::array<int,4> NativeNeighbors::Preview::flags() const {
    std::array<int,4> result;
    static_assert(sizeof(result)==(count_slot-status_slot)*sizeof(double));
    std::memcpy(result.data(),host.data_ptr<double>()+status_slot,sizeof(result));
    return result;
}

int64_t NativeNeighbors::Preview::active() const {
    int64_t result;
    std::memcpy(&result,host.data_ptr<double>()+count_slot,sizeof(result));
    return result;
}

NativeNeighbors::Preview NativeNeighbors::preview(const Tensor& flags,int64_t limit,double cutoff2) {
    // A speculative check reads only the currently allocated candidates and
    // writes private scratch. No model input is touched until prepare() has
    // accepted the geometry, the candidate list and the capacity.
    auto packet=torch::zeros({Preview::count_slot+1},h.options());
    launch_motion(packet);
    auto stream=at::cuda::getCurrentCUDAStream().stream();
    auto copy=[&](int offset,const void* src,size_t bytes) {
        C10_CUDA_CHECK(cudaMemcpyAsync(packet.data_ptr<double>()+offset,src,bytes,
                                       cudaMemcpyDeviceToDevice,stream));
    };
    copy(Preview::status_slot,flags.data_ptr<int>(),4*sizeof(int));
    Tensor prefix,masks;
    if(limit>0 && dst.numel()>limit && dst.numel()<=INT_MAX) {
        prefix=count_edges(cutoff2,masks,true);
        copy(Preview::count_slot,prefix.data_ptr<int64_t>()+prefix.numel()-1,sizeof(int64_t));
    }
    return {packet.cpu(),packet,prefix,masks};
}

bool NativeNeighbors::MotionPacket::affine_decision(
        const Tensor& deformation, double threshold, bool& expired) const {
    auto matrix=deformation.contiguous();
    const auto d=matrix.data_ptr<double>(),packet=host.data_ptr<double>();
    for(int i=0;i<9;++i) {
        if(!std::isfinite(d[i]) || d[i]!=(i%4==0?packet[13+i/4]:0.))return false;
    }
    // max(min(sum orders)) and max(max(sum orders)) bound the actual
    // maximum. Keep Torch's original >= reduction at ambiguous thresholds.
    if(packet[12]>=threshold)expired=true;
    else if(maximum2<threshold)expired=false;
    else return false;
    return true;
}

// Unbiased HotPP only consumes a device inverse on neighbor rebuilds. Sampling
// must always see the current one, including after a change of cell.
void NativeNeighbors::require_inverse() {
    if(!inv.defined()) {
        if(!validated_cell.inverse.defined())validated_cell.inverse=torch::linalg_inv(validated_cell.host);
        inv=validated_cell.inverse.contiguous().to(r.device());
    }
}

void NativeNeighbors::prepare(bool check_sampling_cell, Tensor status, bool cache_cell,
                              bool fuse_displacement,Preview* queued) {
    bool reuse=false,checked_displacement=false,exceeded=false;
    MotionPacket motion;
    if(cache_cell) {
        TORCH_CHECK(status.defined() && (!check_sampling_cell || has_kernel("resident_motion")),
                    "Expected a checked physical neighbor binding");
    }
    if(cache_cell && fuse_displacement && ref_r.defined() && validated_cell.device.defined()
       && supports_preview()) {
        if(queued)motion=decode_motion(queued->host,queued->device);
        else {
            auto packet=torch::zeros({16},h.options());
            launch_motion(packet);
            motion=decode_motion(packet.cpu(),packet);
        }
        reuse=motion.reuse;
    } else if(cache_cell && !check_sampling_cell) {
        status.zero_();
        const auto& last=validated_cell.device;
        // A hit for the last validated cell alone cannot certify the Verlet
        // reference. Compare the two owned CPU boxes first. The CUDA check
        // below also compares all nine entries of the *current* device box.
        double threshold2=0.;
        if(fuse_displacement && last.defined() && ref_r.defined() && skin>0. &&
           torch::equal(ref_box,validated_cell.host)) {
            const double guard=64*std::numeric_limits<double>::epsilon()*
                std::max({cutoff+skin,validated_cell.magnitude,1.});
            // Preserve the subtraction rounding of the stretch=1 branch.
            const double remaining=(cutoff+skin)-cutoff;
            if(remaining>guard) {
                const double threshold=(remaining-guard)/2.;
                threshold2=threshold*threshold;
            }
        }
        const bool combined=threshold2>0. && std::isfinite(threshold2);
        if(combined)
            launch("hotpp_displacement_geometry",unsigned((std::max<int64_t>(n,9)+255)/256),
                   256,0,n,r.data_ptr<double>(),h.data_ptr<double>(),last.data_ptr<double>(),
                   ref_r.data_ptr<double>(),threshold2,status.data_ptr<int>());
        else
            check("hotpp_cell_geometry",r.data_ptr<double>(),h.data_ptr<double>(),
                        last.defined()?last.data_ptr<double>():nullptr,status.data_ptr<int>());
        const int flags=status.item<int>();
        if(flags&1)throw std::invalid_argument("Geometry must be finite");
        reuse=last.defined() && !(flags&2);
        if(combined && reuse) {
            if(flags&8) {
                ++displacement_uncertain; // Original Torch reduction below.
            } else {
                checked_displacement=true;
                exceeded=(flags&4)!=0;
                ++displacement_hits;
            }
        }
    } else if(status.defined()) {
        status.zero_();
        check(check_sampling_cell?"resident_geometry":"hotpp_geometry",r.data_ptr<double>(),h.data_ptr<double>(),
                    static_cast<double*>(nullptr),static_cast<double*>(nullptr),status.data_ptr<int>());
        if(status.item<int>())throw std::invalid_argument("Geometry must be finite");
    } else if(!torch::isfinite(r).all().item<bool>() || !torch::isfinite(h).all().item<bool>())
        throw std::invalid_argument("Geometry must be finite");
    Tensor box,inverse,height;
    if(reuse) {
        box=validated_cell.host;
        inverse=validated_cell.inverse;
        height=validated_cell.height;
        ++cell_hits;
    } else {
        box=motion.host.defined()?motion.host.narrow(0,0,9).view({3,3}):h.cpu();
        auto contiguous_box=box.contiguous();auto hp=contiguous_box.data_ptr<double>();
        double det=0.;
        const bool certified=motion.host.defined() && certified_cell(hp);
        if(check_sampling_cell || !certified) {
            det=torch::linalg_det(box).item<double>();
            if(!std::isfinite(det) || det<=0 || (!certified && torch::linalg_cond(box).item<double>()>1.e12))
                throw std::invalid_argument("Cell must be finite, right-handed and well-conditioned");
        }
        if(!cache_cell || !motion.host.defined()) {
            inverse=torch::linalg_inv(box);
            height=heights(inverse);
        }
        if(check_sampling_cell)for(int a=0;a<3;++a){int b=(a+1)%3,c=(a+2)%3;
            double x=hp[3*b+1]*hp[3*c+2]-hp[3*b+2]*hp[3*c+1];
            double y=hp[3*b+2]*hp[3*c]-hp[3*b]*hp[3*c+2];
            double z=hp[3*b]*hp[3*c+1]-hp[3*b+1]*hp[3*c];
            if(det/std::sqrt((x*x+y*y)+z*z)<=2*sampling)throw std::invalid_argument("Cell heights must be > 2 * neighbor_rc");
        }
        if(cache_cell) {
            auto device=motion.device.defined()?motion.device:box.to(r.device());
            double magnitude=0.;
            for(int k=0;k<9;++k)magnitude=std::max(magnitude,std::abs(hp[k]));
            validated_cell=CellCache{box,device,inverse,height,magnitude};
            inv=Tensor{};
            ++cell_refreshes;
        } else {
            // A direct checked prepare() may interleave with resident calls.
            // Never reuse cached metadata with a different device inverse.
            validated_cell=CellCache{};
            inv=inverse.contiguous().to(r.device());
        }
    }
    // Always evaluate displacement and deformation against the build state.
    // Equal consecutive boxes do not imply unchanged positions or topology.
    bool expired=!ref_r.defined() || skin==0. || exceeded;
    if(!expired && !checked_displacement) {
        bool changed=!torch::equal(ref_box,box);
        const double magnitude=cache_cell?validated_cell.magnitude:absmax(box);
        double basic_guard=64*std::numeric_limits<double>::epsilon()*std::max({cutoff+skin,magnitude,1.});
        double guard=64*std::numeric_limits<double>::epsilon()*std::max({cutoff+skin,magnitude,roundoff,1.});
        auto wide_enough=[&] {
            const double limit=2*(cutoff+skin+guard);
            if(!height.defined()) {
                if(wide_diagonal(box,limit))return true;
                inverse=torch::linalg_inv(box);
                height=heights(inverse);
                validated_cell.inverse=inverse;
                validated_cell.height=height;
            }
            return (height>limit).all().item<bool>();
        };
        if(changed && cell_policy==2)expired=true;
        else if(changed && cell_policy==0 && reference_single_image && wide_enough()) {
            double remaining=skin-corner_motion(ref_box,box);
            double threshold=std::max(0.,(remaining-guard)/2.);threshold*=threshold;
            if(motion.host.defined()) {
                expired=remaining<=guard || motion.maximum2>=threshold;
            } else {
                auto flags=ints({});flags.zero_();
                launch("displacement",(n+127)/128,128,0,r.data_ptr(),ref_r.data_ptr(),ref_wind.data_ptr(),
                    h.data_ptr(),ref_h.data_ptr(),threshold,n,flags.data_ptr());
                expired=remaining<=guard || flags.item<int>()!=0;
            }
        } else {
            double stretch=1.;Tensor deformation;
            if(changed) {
                deformation=torch::linalg_solve(ref_box,box);
                stretch=torch::linalg_svdvals(deformation).min().item<double>();
            }
            double remaining=stretch*(cutoff+skin)-cutoff;
            double threshold=(remaining-basic_guard)/2.;threshold*=threshold;
            if(remaining<=basic_guard)expired=true;
            else if(!changed && motion.host.defined() && cell_policy==0 && reference_single_image
                    && has_kernel("resident_motion") && motion.fixed_decision(threshold,expired)) {
                ++displacement_hits;
            }
            else if(changed && motion.host.defined() && !(cell_policy==0 && reference_single_image)
                    && motion.affine_decision(deformation,threshold,expired)) {
                ++affine_hits;
            }
            else {
                auto reference=changed?torch::matmul(ref_r,deformation.contiguous().to(r.device())):ref_r;
                auto delta=r-reference;
                expired=((delta*delta).sum(1)>=threshold).any().item<bool>();
            }
        }
    }
    if(expired) {
        if(queued) {
            queued->prefix=Tensor{};
            queued->masks=Tensor{};
        }
        if(cache_cell && !height.defined()) {
            inverse=validated_cell.inverse.defined()?validated_cell.inverse:torch::linalg_inv(box);
            height=heights(inverse);
            validated_cell.inverse=inverse;
            validated_cell.height=height;
        }
        rebuild(box,inverse,cache_cell?height:Tensor{});
    }
    ++refreshes;
}

bool NativeNeighbors::build_rows(const Tensor& wrapped, const Tensor& winding, const Tensor& atom_bins,
                                 const Tensor& starts, const Tensor& contents, const int64_t* bins,
                                 const int* reaches, double radius2) {
    // The native service is fully periodic. Keep the general traversal for
    // wider stencils, older kernel packets and sizes outside the scratch budget.
    constexpr int slots=96;
    constexpr int64_t budget=64*1024*1024;
    const bool packed=has_kernel("search_rows_u32");
    const char* kernel=packed?"search_rows_u32":"search_rows";
    const int words=packed?1:4;
    static_assert(budget/(slots*sizeof(int)) < (1<<26));
    if(n>budget/(slots*words*sizeof(int)) || !has_kernel(kernel) || reaches[0]!=1 || reaches[1]!=1 || reaches[2]!=1)
        return false;
    const int save=n>=128?slots:0;
    auto saved=ints({n*save*words});
    auto packet=torch::zeros({n+3},r.options().dtype(torch::kInt64));
    auto counts=packet.narrow(0,1,n);
    auto summary=packet.narrow(0,n+1,2);
    auto visit=[&](bool fill) {
        launch(kernel,unsigned((n+3)/4),128,0,int(n),wrapped.data_ptr(),h.data_ptr(),
               winding.data_ptr(),atom_bins.data_ptr(),int(bins[0]),int(bins[1]),int(bins[2]),
               starts.data_ptr(),contents.data_ptr(),radius2,save,saved.data_ptr(),
               counts.data_ptr(),summary.data_ptr(),fill?rows.data_ptr():nullptr,
               fill?src.data_ptr():nullptr,fill?dst.data_ptr():nullptr,fill?images.data_ptr():nullptr);
    };
    visit(false);
    rows=packet.narrow(0,0,n+1).cumsum(0);
    auto host=summary.cpu();
    const auto total=host.data_ptr<int64_t>()[0], peak=host.data_ptr<int64_t>()[1];
    TORCH_CHECK(total>=0 && total<=27*n*n && peak>=0 && peak<=27*n,
                "Invalid periodic candidate counts");
    maximum=int(std::max<int64_t>(1,peak));
    src=ints({total});dst=ints({total});images=longs({total,3});
    if(total)visit(true);
    return true;
}

void NativeNeighbors::rebuild(const Tensor& box,const Tensor& inverse,const Tensor& cached_height) {
    require_inverse();
    auto fractional=torch::matmul(r,inv);
    auto winding=longs({n,3});
    double magnitude;
    bool bad;
    if(has_kernel("wind_stats")) {
        auto packet=torch::zeros({2},r.options());
        launch("wind_stats",unsigned((3*n+255)/256),256,0,fractional.data_ptr(),int64_t(3*n),7,
               winding.data_ptr(),packet.data_ptr(),r.data_ptr(),packet.data_ptr<double>()+1);
        auto host=packet.cpu();
        unsigned int flags;
        std::memcpy(&flags,host.data_ptr(),sizeof(flags));
        bad=flags!=0;
        magnitude=host.data_ptr<double>()[1];
    } else {
        magnitude=absmax(r);
        auto flag=ints({});flag.zero_();
        launch("wind",(3*n+255)/256,256,0,fractional.data_ptr(),int64_t(3*n),7,winding.data_ptr(),flag.data_ptr());
        bad=flag.item<int>()!=0;
    }
    roundoff=std::max({magnitude,absmax(box),cutoff+skin,1.});
    double radius=std::nextafter(cutoff+skin+64*std::numeric_limits<double>::epsilon()*roundoff,
                                std::numeric_limits<double>::infinity());
    if(!std::isfinite(radius*radius))throw std::invalid_argument("Unrepresentable neighbor radius");
    auto height=cached_height.defined()?cached_height:heights(inverse);
    reference_single_image=(height>2*radius).all().item<bool>();
    if(bad)throw std::invalid_argument("Fractional coordinates must be finite with magnitude < 2**40");
    auto wrapped=(r-torch::matmul(winding.to(torch::kFloat64),h)).contiguous();
    fractional-=winding;
    auto heights_cpu=height.contiguous();auto hp=heights_cpu.data_ptr<double>();
    int64_t budget=std::max(int64_t(1024),8*n),bins[3];
    for(int k=0;k<3;++k)bins[k]=std::max(int64_t(1),int64_t(std::min(std::floor(hp[k]/radius),double(budget))));
    while(bins[0]>budget/bins[1]/bins[2]){int k=0;for(int a=1;a<3;++a)if(bins[a]>bins[k])k=a;bins[k]=std::max(int64_t(1),bins[k]/2);}
    int reaches[3];for(int k=0;k<3;++k){double v=radius*bins[k]/hp[k];if(!std::isfinite(v)||v>=INT32_MAX/4)throw std::invalid_argument("Image stencil overflow");reaches[k]=std::max(1,int(std::ceil(v)));}
    if(int64_t(2*reaches[0]+1)*(2*reaches[1]+1)*(2*reaches[2]+1)>1000000)throw std::invalid_argument("Image stencil too large");
    auto atom_bins=ints({n,3}),ids=longs({n}),bin_counts=torch::zeros({bins[0]*bins[1]*bins[2]},r.options().dtype(torch::kInt64));
    launch("bins",(n+127)/128,128,0,fractional.data_ptr(),n,0.,0.,0.,double(bins[0]),double(bins[1]),double(bins[2]),
           bins[0],bins[1],bins[2],atom_bins.data_ptr(),ids.data_ptr(),bin_counts.data_ptr());
    auto starts=torch::cat({torch::zeros({1},r.options().dtype(torch::kInt64)),bin_counts.cumsum(0)});
    auto contents=torch::argsort(ids,true,0,false).to(torch::kInt32);
    if(!build_rows(wrapped,winding,atom_bins,starts,contents,bins,reaches,radius*radius))
        build_general_rows(wrapped,winding,atom_bins,starts,contents,bins,reaches,radius*radius);
    const auto total=dst.numel();
    if(total) {
        if(maximum<=1024){int width=1;while(width<maximum)width*=2;launch("row_sort",n,width,32*width,rows.data_ptr(),dst.data_ptr(),images.data_ptr());}
        else {auto order=torch::arange(total,r.options().dtype(torch::kInt64));for(int k=2;k>=0;--k)order=order.index_select(0,torch::argsort(images.select(1,k).index_select(0,order),true,0,false));order=order.index_select(0,torch::argsort(dst.index_select(0,order),true,0,false));order=order.index_select(0,torch::argsort(src.index_select(0,order),true,0,false));src=src.index_select(0,order);dst=dst.index_select(0,order);images=images.index_select(0,order);}
    }
    ref_r=r.clone();ref_h=h.clone();ref_box=box.clone();ref_wind=winding;++builds;
}

void NativeNeighbors::build_general_rows(const Tensor& wrapped, const Tensor& winding, const Tensor& atom_bins,
                                         const Tensor& starts, const Tensor& contents, const int64_t* bins,
                                         const int* reaches, double radius2) {
    auto counts=longs({n});
    auto dbins=torch::tensor({int(bins[0]),int(bins[1]),int(bins[2])},torch::kInt32).to(r.device());
    auto reach=torch::tensor({reaches[0],reaches[1],reaches[2]},torch::kInt32).to(r.device());
    auto periodic=torch::ones({3},r.options().dtype(torch::kInt32));
    Tensor saved;
    bool capture=n>=128 && n<=65536;
    if(capture)saved=ints({n*64*4});
    auto search=[&](const std::string& name,int fill) {
        if(name=="capture")launch(name,(n+127)/128,128,0,int(n),wrapped.data_ptr(),h.data_ptr(),winding.data_ptr(),atom_bins.data_ptr(),dbins.data_ptr(),reach.data_ptr(),periodic.data_ptr(),starts.data_ptr(),contents.data_ptr(),radius2,fill,counts.data_ptr(),rows.defined()?rows.data_ptr():nullptr,src.defined()?src.data_ptr():nullptr,dst.defined()?dst.data_ptr():nullptr,images.defined()?images.data_ptr():nullptr,saved.data_ptr());
        else launch(name,(n+127)/128,128,0,int(n),wrapped.data_ptr(),h.data_ptr(),winding.data_ptr(),atom_bins.data_ptr(),dbins.data_ptr(),reach.data_ptr(),periodic.data_ptr(),starts.data_ptr(),contents.data_ptr(),radius2,fill,counts.data_ptr(),rows.defined()?rows.data_ptr():nullptr,src.defined()?src.data_ptr():nullptr,dst.defined()?dst.data_ptr():nullptr,images.defined()?images.data_ptr():nullptr);
    };
    search(capture?"capture":"search",0);
    rows=torch::cat({torch::zeros({1},r.options().dtype(torch::kInt64)),counts.cumsum(0)});
    auto total=rows[-1].item<int64_t>();
    auto row_max=counts.max().item<int64_t>();
    TORCH_CHECK(row_max <= INT_MAX, "Native neighbor row exceeds int32 capacity");
    maximum=int(std::max(int64_t(1),row_max));
    src=ints({total});dst=ints({total});images=longs({total,3});
    if(total) {
        if(capture){launch("pack_capture",(n+127)/128,128,0,int(n),saved.data_ptr(),counts.data_ptr(),rows.data_ptr(),winding.data_ptr(),src.data_ptr(),dst.data_ptr(),images.data_ptr());if(maximum>64)search("overflow",1);}
        else search("search",1);
    }
}

// Keep integer image multiplicity and candidate order, including multiple
// images of a single atom. Check capacity before writing the captured inputs.
NativeNeighbors::Tensor NativeNeighbors::count_edges(double cutoff2,Tensor& masks,bool native_pack) {
    const auto edges=dst.numel();
    if(native_pack && edges && has_kernel("hotpp_count_masks") && has_kernel("hotpp_pack_masks")) {
        const auto words=(edges+31)/32;
        masks=ints({words});
        auto counts=longs({words+1});
        launch("hotpp_count_masks",unsigned((edges+255)/256),256,0,edges,src.data_ptr(),
               dst.data_ptr(),images.data_ptr(),r.data_ptr(),h.data_ptr(),cutoff2,
               counts.data_ptr(),masks.data_ptr());
        return counts.cumsum(0);
    }
    auto prefix=longs({edges+1});
    prefix.zero_();
    if(edges)
        launch("hotpp_count",unsigned((edges+255)/256),256,0,edges,src.data_ptr(),dst.data_ptr(),
               images.data_ptr(),r.data_ptr(),h.data_ptr(),cutoff2,prefix.data_ptr());
    return prefix.cumsum(0);
}

bool NativeNeighbors::stage_hotpp(Tensor i, Tensor j, Tensor offsets, double cutoff2, Tensor coordinates,
                                  const Preview* queued) {
    const auto edges=dst.numel(), limit=i.numel();
    const auto blocks=[](int64_t count){return unsigned((count+255)/256);};
    TORCH_CHECK(edges<=INT_MAX && limit<=INT_MAX, "HotPP edge range exceeds int32");
    const bool reuse=queued && queued->prefix.defined();
    Tensor masks=reuse ? queued->masks : Tensor{};
    auto prefix=reuse ? queued->prefix : count_edges(cutoff2,masks,coordinates.defined());
    // Each candidate contributes either 0 or 1. Re-evaluate this bound for
    // every rebuilt list, independently of the preceding physical edge count.
    const bool read_count=!coordinates.defined() || edges>limit;
    int64_t active=0;
    if(read_count) {
        active=reuse ? queued->active() : prefix[prefix.numel()-1].item<int64_t>();
        TORCH_CHECK(active>=0 && active<=limit, "HotPP resident edge capacity exceeded (",active," > ",limit,
                    "). Restore a complete checkpoint and prepare with a larger resident_edge_capacity.");
    }
    if(masks.defined()) {
        TORCH_CHECK(coordinates.defined(), "HotPP mask compaction requires the native I/O bridge");
        launch("hotpp_pack_masks",blocks(std::max({edges,limit,n})),256,0,edges,limit,n,
               src.data_ptr(),dst.data_ptr(),images.data_ptr(),h.data_ptr(),prefix.data_ptr(),
               i.data_ptr<int64_t>(),j.data_ptr<int64_t>(),offsets.data_ptr(),
               float(std::sqrt(cutoff2)+1.0),r.data_ptr<double>(),coordinates.data_ptr(),masks.data_ptr());
    } else if(coordinates.defined()) {
        launch("hotpp_native_pack",blocks(std::max({edges,limit,n})),256,0,edges,limit,n,
               src.data_ptr(),dst.data_ptr(),images.data_ptr(),h.data_ptr(),prefix.data_ptr(),
               i.data_ptr<int64_t>(),j.data_ptr<int64_t>(),offsets.data_ptr(),
               float(std::sqrt(cutoff2)+1.0),r.data_ptr<double>(),coordinates.data_ptr());
    } else {
        launch("hotpp_pack",blocks(std::max(edges,limit)),256,0,edges,limit,active,n,
               src.data_ptr(),dst.data_ptr(),images.data_ptr(),h.data_ptr(),prefix.data_ptr(),
               i.data_ptr<int64_t>(),j.data_ptr<int64_t>(),offsets.data_ptr(),
               float(std::sqrt(cutoff2)+1.0));
    }
    return read_count;
}

void NativeNeighbors::select() {
    if(!rows.defined())throw std::runtime_error("Prepare neighbors before selecting pairs");
    require_inverse();
    int64_t edges=dst.numel();auto selected=ints({(edges+31)/32+n});auto buffer=torch::zeros({n+2},r.options().dtype(torch::kInt64));
    auto output_rows=buffer.slice(0,0,n+1);
    launch("select",(n*32+127)/128,128,0,int(n),edges,rows.data_ptr(),src.data_ptr(),dst.data_ptr(),images.data_ptr(),r.data_ptr(),h.data_ptr(),inv.data_ptr(),sampling*sampling,capacity,selected.data_ptr(),output_rows.data_ptr(),buffer.data_ptr());
    output_rows.copy_(output_rows.cumsum(0));
    if(buffer[n+1].item<int64_t>())throw std::invalid_argument("Neighbor images, duplicates or capacity violate the minimum-image contract");
    launch("pack",(n*32+127)/128,128,0,int(n),rows.data_ptr(),output_rows.data_ptr(),dst.data_ptr(),selected.data_ptr(),pairs_.data_ptr());
    count_.copy_(output_rows[n]);
    launch("pad",(n*capacity+255)/256,256,0,pairs_.data_ptr(),mask_.data_ptr(),count_.data_ptr(),n*capacity,n);
}

void bind_native_neighbors(py::module_& m) {
    py::class_<NativeNeighbors,std::shared_ptr<NativeNeighbors>>(m,"NativeNeighbors")
        .def(py::init<torch::Tensor,torch::Tensor,double,double,double,int64_t,std::map<std::string,uintptr_t>>())
        .def("set_policy",&NativeNeighbors::set_policy)
        .def("prepare",[](NativeNeighbors& list){ list.prepare(); },py::call_guard<py::gil_scoped_release>())
        .def("select",&NativeNeighbors::select,py::call_guard<py::gil_scoped_release>())
        .def("candidates",&NativeNeighbors::candidates).def("packet",&NativeNeighbors::packet)
        .def_property_readonly("rebuild_count",&NativeNeighbors::rebuild_count)
        .def_property_readonly("refresh_count",&NativeNeighbors::refresh_count)
        .def_property_readonly("max_neighbors",&NativeNeighbors::max_neighbors);
}
