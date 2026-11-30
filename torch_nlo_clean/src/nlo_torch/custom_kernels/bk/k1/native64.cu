// Reuse the readable CUDA K1 expression and its double-precision quadrature nodes.
#include <type_traits>
#define NLO_K1_EMBEDDED
#include "kernel.cu"

namespace {
template <bool parent_lo, bool parent_resummation>
__global__ void native_k1_kernel(
    const double* parents,double* output,int rows,K1Parameters64 p,
    const double* radial_nodes,const double* radial_weights,
    const double* angular_nodes,const double* angular_weights,int radial_order,int angular_order
) {
    __shared__ double sums[256];
    int row=blockIdx.x, lane=threadIdx.x;
    double total=0;
    int count=(p.grid_points-1)*radial_order*angular_order;
    double r=parents[row];
    for(int sample=lane;sample<count;sample+=blockDim.x) {
        int interval=sample/(radial_order*angular_order);
        int radial=sample/angular_order%radial_order,angular=sample%angular_order;
        double half=(p.log_grid[interval+1]-p.log_grid[interval])/2;
        double centre=(p.log_grid[interval+1]+p.log_grid[interval])/2;
        double z=exp(centre+half*radial_nodes[radial]);
        double v=(angular_nodes[angular]+1)/2;
        double weight=half*radial_weights[radial]*angular_weights[angular]*M_PI*v;
        total+=k1_integrand64<parent_lo,parent_resummation>(r,z,M_PI*v*v,p)*(2*z*z)*weight;
    }
    sums[lane]=total;__syncthreads();
    for(int stride=128;stride>0;stride/=2) {
        if(lane<stride)sums[lane]+=sums[lane+stride];
        __syncthreads();
    }
    if(lane==0)output[row]=sums[0];
}

torch::Tensor native_k1(
    torch::Tensor parents,torch::Tensor grid,torch::Tensor log_grid,
    torch::Tensor a,torch::Tensor b,torch::Tensor c,torch::Tensor d,
    torch::Tensor radial_nodes,torch::Tensor radial_weights,
    torch::Tensor angular_nodes,torch::Tensor angular_weights,
    double nc,int64_t nf,double minr,double ksub,double b0,double lambda2,
    double scale,double logmu,bool active_nf,double lambda0,double lambda3,double lambda4,double lambda5,
    bool parent_lo,bool parent_resummation
) {
    for(const auto& t:{parents,grid,log_grid,a,b,c,d,radial_nodes,radial_weights,angular_nodes,angular_weights}) {
        TORCH_CHECK(t.is_cuda() && t.scalar_type()==torch::kFloat64 && t.is_contiguous(),"native K1 requires contiguous CUDA float64 tensors");
        TORCH_CHECK(t.device()==parents.device(),"native K1 tensors must use one device");
    }
    TORCH_CHECK(parents.dim()==1 && parents.numel()>0,"parents must be a nonempty vector");
    TORCH_CHECK(grid.dim()==1 && grid.numel()>=3 && log_grid.sizes()==grid.sizes(),"invalid K1 grid");
    TORCH_CHECK(a.numel()==grid.numel()-1 && b.sizes()==a.sizes() && c.sizes()==a.sizes() && d.sizes()==a.sizes(),"invalid K1 spline");
    K1Parameters64 p{grid.data_ptr<double>(),log_grid.data_ptr<double>(),a.data_ptr<double>(),b.data_ptr<double>(),c.data_ptr<double>(),d.data_ptr<double>(),static_cast<int>(grid.numel()),nc,static_cast<double>(nf),minr,ksub,b0,lambda2,scale,logmu,active_nf,lambda0,lambda3,lambda4,lambda5};
    auto out=torch::empty_like(parents);
    // Choose a compiled specialization once per launch, not for every geometry.
    auto launch = [&](auto lo, auto resum) {
        native_k1_kernel<decltype(lo)::value,decltype(resum)::value>
            <<<parents.numel(),256,0,at::cuda::getCurrentCUDAStream()>>>(
                parents.data_ptr<double>(),out.data_ptr<double>(),parents.numel(),p,
                radial_nodes.data_ptr<double>(),radial_weights.data_ptr<double>(),
                angular_nodes.data_ptr<double>(),angular_weights.data_ptr<double>(),
                radial_nodes.numel(),angular_nodes.numel());
    };
    if (parent_lo) {
        if (parent_resummation) launch(std::true_type{},std::true_type{});
        else launch(std::true_type{},std::false_type{});
    } else {
        if (parent_resummation) launch(std::false_type{},std::true_type{});
        else launch(std::false_type{},std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("integrals",&native_k1);}
