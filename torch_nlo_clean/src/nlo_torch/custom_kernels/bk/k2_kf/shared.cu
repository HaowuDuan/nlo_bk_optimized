#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <algorithm>

namespace {
constexpr int bins = 32;
constexpr int fields = 12;
constexpr int threads = 128;

__device__ double unit_pdf(double u, const double* edges) {
    if (!(u >= 0.0 && u < 1.0)) return 0.0;
    int lower = 0, upper = bins;
    while (lower < upper) {
        int mid = (lower + upper) / 2;
        if (u >= edges[mid + 1]) lower = mid + 1; else upper = mid;
    }
    return 1.0 / (bins * (edges[lower + 1] - edges[lower]));
}

__device__ double centre_pdf(
    double x, double y, double centre, const double* radial_edges,
    const double* angular_edges, double low, double width
) {
    double distance = hypot(x - centre, y);
    if (!(distance > 0.0)) return 0.0;
    double angle = atan2(y, x - centre);
    if (angle < 0.0) angle += 2.0 * M_PI;
    return unit_pdf((log(distance) - low) / width, radial_edges) *
        unit_pdf(angle / (2.0 * M_PI), angular_edges) /
        (width * 2.0 * M_PI * distance * distance);
}

__global__ void prepare_kernel(
    const double* points, const double* edges, double* prepared, int count,
    double low, double width, bool two_centres, bool all_placements, double nf, double nc
) {
    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= count) return;
    int placement = blockIdx.y;
    double mapped[4];
    for (int dim = 0; dim < 4; ++dim) {
        double q = fmin(fmax(points[sample * 6 + dim], 0x1p-53), 1.0 - 0x1p-53) * bins;
        int bin = min(static_cast<int>(q), bins - 1);
        double left = edges[dim * 33 + bin];
        mapped[dim] = left + (q - bin) * (edges[dim * 33 + bin + 1] - left);
    }
    double centre1 = two_centres && (all_placements ? (placement & 1) : points[sample*6+4] >= 0.5);
    double centre2 = two_centres && (all_placements ? (placement >> 1) : points[sample*6+5] >= 0.5);
    double rho1 = exp(low + width * mapped[0]), rho2 = exp(low + width * mapped[1]);
    double x1 = centre1 + rho1 * cos(2*M_PI*mapped[2]);
    double y1 = rho1 * sin(2*M_PI*mapped[2]);
    double x2 = centre2 + rho2 * cos(2*M_PI*mapped[3]);
    double y2 = rho2 * sin(2*M_PI*mapped[3]);
    double d[5] = {hypot(x1-1,y1), hypot(x1,y1), hypot(x2-1,y2), hypot(x2,y2), hypot(x1-x2,y1-y2)};
    double* out = prepared + (static_cast<int64_t>(placement)*count + sample)*fields;
    bool valid = true;
    double smallest = 1.0;
    for (int i = 0; i < 5; ++i) {
        valid = valid && d[i] > 0.0 && isfinite(d[i]);
        out[i] = log(fmax(d[i], 1e-300));
        smallest = fmin(smallest, d[i]);
    }
    out[5] = log(fmax(smallest, 1e-300));
    for (int i = 6; i < fields; ++i) out[i] = 0.0;
    if (!valid) return;
    double q1 = centre_pdf(x1,y1,0,edges,edges+66,low,width);
    double q2 = centre_pdf(x2,y2,0,edges+33,edges+99,low,width);
    if (two_centres) {
        q1 = 0.5*(q1 + centre_pdf(x1,y1,1,edges,edges+66,low,width));
        q2 = 0.5*(q2 + centre_pdf(x2,y2,1,edges+33,edges+99,low,width));
    }
    if (!(q1 > 0 && q2 > 0)) return;
    double A = (d[0]*d[3])*(d[0]*d[3]);
    double B = (d[2]*d[1])*(d[2]*d[1]);
    double D = d[4]*d[4], D2 = D*D;
    double u = (A-B)/(A+B), u2 = u*u;
    double L, delta, logarithm;
    // Removable A=B singularities: log(A/B)/(A-B) and (A+B)*L-2.
    if (fabs(u) < 1e-3) {
        double series = 1.0/3.0 + u2*(1.0/5.0 + u2*(1.0/7.0 + u2/9.0));
        double t = 1 + u2*series;
        L = 2*t/(A+B);
        delta = 2*u2*series;
        logarithm = 2*u*t;
    } else {
        logarithm = log(A)-log(B);
        L = logarithm/(A-B);
        delta = (A+B)*L-2;
    }
    double common = (delta - 4*D*L)/D2;
    double k2 = common + L/A + logarithm/(A*D);
    double k2_swap = common + L/B - logarithm/(B*D);
    double kf = (-delta + D*L)/D2 * nf/nc;
    double weight = 1.0/(q1*q2);
    out[6] = isfinite(k2*weight) ? k2*weight : 0.0;
    out[7] = isfinite(k2_swap*weight) ? k2_swap*weight : 0.0;
    out[8] = isfinite(kf*weight) ? kf*weight : 0.0;
    out[9] = out[8];
    out[10] = k2;
    out[11] = k2_swap;
}

struct Physics {
    double nc, nf, b0, lambda_squared, scale_numerator, log_mu0;
    bool symmetrize;
    bool smooth_active;
    double lambda0, lambda3, lambda4, lambda5;
};

template <bool active>
__device__ double alpha(double log_r, const Physics& p) {
    if constexpr (active) {
        if (p.smooth_active) {
            const double log_q = 0.5*log(p.scale_numerator)-log_r;
            const double lambdas[3] = {p.lambda3,p.lambda4,p.lambda5};
            const double q2 = p.scale_numerator*exp(-2*log_r);
            double branch[3];
            for (int i=0; i<3; ++i) {
                const double beta0 = (33-2*(3+i))/(12*M_PI);
                branch[i] = 1/(beta0*log(q2/(lambdas[i]*lambdas[i])+p.lambda0));
            }
            const double charm = 1/(1+exp(-(log_q-log(1.4))/0.25));
            const double bottom = 1/(1+exp(-(log_q-log(4.18))/0.25));
            const double light = (1-charm)*branch[0]+charm*branch[1];
            return (1-bottom)*light+bottom*branch[2];
        }
        double q2 = p.scale_numerator*exp(-2*log_r);
        double nf = q2 < 1.3*1.3 ? 3 : (q2 < 4.5*4.5 ? 4 : 5);
        double lambda = nf == 3 ? 0.146159 : (nf == 4 ? 0.122944 : 0.0904389);
        double log_arg = q2/(lambda*lambda);
        double value = 4*M_PI/((11-2*nf/3)*log(log_arg));
        return log_arg < 1 || value > 1 ? 1.0 : value;
    } else {
        double right = 5*(log(p.scale_numerator/p.lambda_squared)-2*log_r);
        double maximum = fmax(p.log_mu0,right);
        return 1.0/(p.b0*0.2*(maximum+log1p(exp(-fabs(p.log_mu0-right)))));
    }
}

__device__ double log_spline(
    double x, const double* grid, const double* a, const double* b,
    const double* c, const double* d, int size
) {
    if (x < grid[0]) return 0.0;
    if (x > grid[size-1]) return -INFINITY;
    int last = size-2;
    int interval = min(max(static_cast<int>((x-grid[0])*(size-1)/(grid[size-1]-grid[0])),0),last);
    if (x < grid[interval] || (interval < last && x >= grid[interval+1])) {
        int lower = 0, upper = size;
        while (lower < upper) {
            int mid = (lower+upper)/2;
            if (x >= grid[mid]) lower=mid+1; else upper=mid;
        }
        interval = min(max(lower-1,0),last);
    }
    double dx=x-grid[interval];
    return a[interval]+dx*(b[interval]+dx*(c[interval]+dx*d[interval]));
}

__device__ double exp_difference(double a, double b) {
    if (a == -INFINITY) return -exp(b);
    if (b == -INFINITY) return exp(a);
    return a >= b ? -exp(a)*expm1(b-a) : exp(b)*expm1(a-b);
}

template <bool parent_coupling, bool active>
__global__ void estimate_kernel(
    const double* parents, const double* prepared,
    const double* grid, const double* a, const double* b, const double* c, const double* d,
    double* partial_k2, double* partial_kf, double* partial_square, double* absolute,
    int samples, int placements, int size, int offset, int batch_count, int blocks, Physics p
) {
    int row=blockIdx.y, local=blockIdx.x*blockDim.x+threadIdx.x, sample=offset+local;
    __shared__ double sum2[threads], sumf[threads], square[threads], log_parent, alpha_parent;
    if (threadIdx.x == 0) {
        log_parent=log(parents[row]);
        alpha_parent=alpha<active>(log_parent,p);
    }
    __syncthreads();
    double result2=0, resultf=0;
    if (local < batch_count) {
        for (int placement=0; placement<placements; ++placement) {
            const double* v=prepared+(static_cast<int64_t>(placement)*samples+sample)*fields;
            double s[5];
            for (int i=0; i<5; ++i) s[i]=log_spline(log_parent+v[i],grid,a,b,c,d,size);
            double dipole=exp(s[0])*exp_difference(s[1],s[4]+s[3]);
            double swap=exp(s[2])*exp_difference(s[3],s[4]+s[1]);
            // Retain the reference's absolute kernel/dipole cut in physical units.
            double r4=exp(4*log_parent);
            bool cut=fabs(v[10])/r4>1e10 && fabs(dipole)<1e-10;
            bool cut_swap=fabs(v[11])/r4>1e10 && fabs(swap)<1e-10;
            double k2=cut ? 0 : v[6]*dipole;
            double k2_swap=cut_swap ? 0 : v[7]*swap;
            double kf=-v[8]*exp(s[1])*exp_difference(s[2],s[0]);
            double kf_swap=-v[9]*exp(s[3])*exp_difference(s[0],s[2]);
            double coupling=parent_coupling ? alpha_parent : alpha<active>(log_parent+v[5],p);
            double scale=(coupling*p.nc)*(coupling*p.nc)/(8*pow(M_PI,4.0));
            result2+=(p.symmetrize ? 0.5*(k2+k2_swap) : k2)*scale/placements;
            resultf+=(p.symmetrize ? 0.5*(kf+kf_swap) : kf)*scale/placements;
        }
        result2=isfinite(result2) ? result2 : 0;
        resultf=isfinite(resultf) ? resultf : 0;
        if (absolute) absolute[static_cast<int64_t>(row)*samples+sample]=fabs(result2+resultf);
    }
    sum2[threadIdx.x]=result2;
    sumf[threadIdx.x]=resultf;
    square[threadIdx.x]=(result2+resultf)*(result2+resultf);
    __syncthreads();
    for (int stride=threads/2; stride>0; stride/=2) {
        if (threadIdx.x<stride) {
            sum2[threadIdx.x]+=sum2[threadIdx.x+stride];
            sumf[threadIdx.x]+=sumf[threadIdx.x+stride];
            square[threadIdx.x]+=square[threadIdx.x+stride];
        }
        __syncthreads();
    }
    if (threadIdx.x==0) {
        int64_t index=static_cast<int64_t>(row)*blocks+offset/threads+blockIdx.x;
        partial_k2[index]=sum2[0]; partial_kf[index]=sumf[0]; partial_square[index]=square[0];
    }
}

__global__ void totals_kernel(
    const double* partial2,const double* partialf,const double* partialsq,
    double* value,double* error,double* k2,double* kf,int blocks,int samples
) {
    __shared__ double a[threads],b[threads],c[threads];
    double x=0,y=0,z=0;
    for (int i=threadIdx.x;i<blocks;i+=threads) {
        int64_t j=static_cast<int64_t>(blockIdx.x)*blocks+i;
        x+=partial2[j]; y+=partialf[j]; z+=partialsq[j];
    }
    a[threadIdx.x]=x;b[threadIdx.x]=y;c[threadIdx.x]=z;__syncthreads();
    for (int stride=threads/2;stride>0;stride/=2) {
        if (threadIdx.x<stride) {a[threadIdx.x]+=a[threadIdx.x+stride];b[threadIdx.x]+=b[threadIdx.x+stride];c[threadIdx.x]+=c[threadIdx.x+stride];}
        __syncthreads();
    }
    if (threadIdx.x==0) {
        k2[blockIdx.x]=a[0]/samples;kf[blockIdx.x]=b[0]/samples;
        value[blockIdx.x]=(a[0]+b[0])/samples;
        error[blockIdx.x]=sqrt(fmax(0.0,c[0]-(a[0]+b[0])*(a[0]+b[0])/samples)/(samples-1)/samples);
    }
}

void check(const torch::Tensor& t) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type()==torch::kFloat64 && t.is_contiguous(),"shared BK tensors must be contiguous CUDA float64");
}

torch::Tensor prepare(
    torch::Tensor points,torch::Tensor edges,double low,double high,
    bool two_centres,bool all_placements,double nf,double nc
) {
    check(points);check(edges);
    TORCH_CHECK(points.dim()==2 && points.size(1)==6 && points.size(0)>=2,"points must have shape [N>=2,6]");
    TORCH_CHECK(edges.sizes()==torch::IntArrayRef({4,33}) && edges.device()==points.device(),"edges must match [4,33] on the points device");
    TORCH_CHECK(low<high && std::isfinite(low) && std::isfinite(high),"invalid relative window");
    int count=points.size(0),placements=two_centres && all_placements ? 4 : 1;
    auto output=torch::empty({placements,count,fields},points.options());
    prepare_kernel<<<dim3((count+threads-1)/threads,placements),threads,0,at::cuda::getCurrentCUDAStream()>>>(
        points.data_ptr<double>(),edges.data_ptr<double>(),output.data_ptr<double>(),count,low,high-low,two_centres,all_placements,nf,nc
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();return output;
}

std::vector<torch::Tensor> estimate(
    torch::Tensor parents,torch::Tensor prepared,torch::Tensor grid,
    torch::Tensor a,torch::Tensor b,torch::Tensor c,torch::Tensor d,
    bool parent_coupling,bool return_weights, double nf,double nc,bool symmetrize,
    double b0,double lambda_squared,double scale_numerator,double log_mu0,
    bool smooth_active,double lambda0,double lambda3,double lambda4,double lambda5
) {
    for (auto& t:{parents,prepared,grid,a,b,c,d}) {check(t);TORCH_CHECK(t.device()==parents.device(),"all shared BK tensors must use one device");}
    TORCH_CHECK(parents.dim()==1 && parents.numel()>0,"parents must be a nonempty vector");
    TORCH_CHECK(prepared.dim()==3 && prepared.size(2)==fields && (prepared.size(0)==1 || prepared.size(0)==4),"invalid prepared geometry");
    TORCH_CHECK(grid.dim()==1 && grid.numel()>=3 && a.numel()==grid.numel()-1 && b.sizes()==a.sizes() && c.sizes()==a.sizes() && d.sizes()==a.sizes(),"invalid spline coefficients");
    int samples=prepared.size(1),placements=prepared.size(0),rows=parents.numel(),blocks=(samples+threads-1)/threads;
    auto p2=torch::empty({rows,blocks},parents.options()),pf=torch::empty_like(p2),ps=torch::empty_like(p2);
    auto value=torch::empty_like(parents),error=torch::empty_like(parents),k2=torch::empty_like(parents),kf=torch::empty_like(parents);
    auto absolute=return_weights ? torch::empty({rows,samples},parents.options()) : torch::empty({0},parents.options());
    Physics p{nc,nf,b0,lambda_squared,scale_numerator,log_mu0,symmetrize,smooth_active,lambda0,lambda3,lambda4,lambda5};
    auto stream=at::cuda::getCurrentCUDAStream();
    for (int offset=0;offset<samples;offset+=65536) {
        int count=std::min(65536,samples-offset);
        auto launch=[&](auto parent,auto active) {
            estimate_kernel<decltype(parent)::value,decltype(active)::value><<<dim3((count+threads-1)/threads,rows),threads,0,stream>>>(
                parents.data_ptr<double>(),prepared.data_ptr<double>(),grid.data_ptr<double>(),a.data_ptr<double>(),b.data_ptr<double>(),c.data_ptr<double>(),d.data_ptr<double>(),
                p2.data_ptr<double>(),pf.data_ptr<double>(),ps.data_ptr<double>(),return_weights?absolute.data_ptr<double>():nullptr,
                samples,placements,grid.numel(),offset,count,blocks,p
            );
        };
        if(parent_coupling) {if(smooth_active || nf>3)launch(std::true_type{},std::true_type{});else launch(std::true_type{},std::false_type{});}
        else {if(smooth_active || nf>3)launch(std::false_type{},std::true_type{});else launch(std::false_type{},std::false_type{});}
    }
    totals_kernel<<<rows,threads,0,stream>>>(p2.data_ptr<double>(),pf.data_ptr<double>(),ps.data_ptr<double>(),value.data_ptr<double>(),error.data_ptr<double>(),k2.data_ptr<double>(),kf.data_ptr<double>(),blocks,samples);
    C10_CUDA_KERNEL_LAUNCH_CHECK();return {value,error,k2,kf,absolute};
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("prepare",&prepare);
    m.def("estimate",&estimate);
}
