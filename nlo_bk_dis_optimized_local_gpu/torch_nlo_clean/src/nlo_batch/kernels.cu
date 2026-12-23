// All arrays use the project's 571-point log grid. The batch dimension
// never mixes dipoles, running couplings or error estimates between rows.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "k1_math.cuh"
constexpr int R=570, NR=571, Z=R*8, H=Z*24, T=128;
using F=double;
using I=int;
struct alignas(16) D {F x,y,z,w; __device__ D(F a,F b,F c,F d):x(a),y(b),z(c),w(d){} };
__device__ inline F poly(D p,F x){return p.x+x*(p.y+x*(p.z+x*p.w));}

// Batched natural spline solves. One Thomas solve per (row,N or S).
__global__ void splines(const F *grid,const F *N,D *C){
    int row=blockIdx.x, s=blockIdx.y;
    const F *n=N+row*NR;
    D *co=C+(2*row+s)*(R+2);
    __shared__ F y[NR],h[R],rhs[NR],u[NR];
    for(int i=threadIdx.x;i<NR;i+=blockDim.x){
        F a=fmin(1.,fmax(0.,s ? 1.-n[i] : n[i]));
        y[i]=a>0 ? log(a) : -40.;
        if(i<R) h[i]=grid[i+1]-grid[i];
    }
    __syncthreads();
    for(int i=threadIdx.x+1;i<R;i+=blockDim.x)
        rhs[i]=6*((y[i+1]-y[i])/h[i]-(y[i]-y[i-1])/h[i-1]);
    __syncthreads();
    if(threadIdx.x==0){
        rhs[0]=rhs[R]=u[0]=0.;
        #pragma unroll 1
        for(int i=1;i<R;++i){
            F den=__dsub_rn(2*(h[i-1]+h[i]),__dmul_rn(h[i-1],u[i-1]));
            u[i]=h[i]/den;
            rhs[i]=__dsub_rn(rhs[i],__dmul_rn(h[i-1],rhs[i-1]))/den;
        }
        #pragma unroll 1
        for(int i=R-2;i>0;--i)
            rhs[i]=__dsub_rn(rhs[i],__dmul_rn(u[i],rhs[i+1]));
        co[R]=D(s ? 0. : -INFINITY,0,0,0);
        co[R+1]=D(s ? -INFINITY : 0.,0,0,0);
    }
    __syncthreads();
    for(int i=threadIdx.x;i<R;i+=blockDim.x)
        co[i]=D(y[i],(y[i+1]-y[i])/h[i]-h[i]*(2*rhs[i]+rhs[i+1])/6.,
                           rhs[i]*.5,(rhs[i+1]-rhs[i])/(6*h[i]));
}

__global__ void k1_table(const F *r,const F *g,const F *nodes,const F *phys,const F *c2,
                         F *wt,I *idx,F *delta,F *dy){
    int parent=blockIdx.y+1, j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=H) return;
    int interval=j/(8*24), radial=(j/24)%8, angle=j%24;
    F half=(g[interval+1]-g[interval])*.5, mid=(g[interval+1]+g[interval])*.5;
    F z=exp(mid+half*nodes[radial]), v=(nodes[16+angle]+1)*.5;
    F weight=half*nodes[8+radial]*nodes[40+angle]*M_PI*v;
    F a=r[parent], theta=M_PI*v*v;
    int id=(parent-1)*H+j;
    if (blockIdx.z==0){
        F st=sin(theta*.5);
        F x=sqrt(fmax(0.,(a-z)*(a-z)+4*a*z*st*st)),lx=log(x);
        int k=min(R-1,max(0,int((lx-g[0])*R/(g[R]-g[0]))));
        if(x<r[0]) k=R;
        if(x>r[R]) k=R+1;
        idx[id]=k;
        delta[id]=k<R ? lx-g[k] : 0.;
        if(parent==1 && angle==0) dy[j/24]=log(z)-g[interval];
    }
    K1Parameters64 p{r,g,nullptr,nullptr,nullptr,nullptr,NR,
        phys[0],phys[1],r[0],phys[2],0.,0.,4*c2[blockIdx.z],0.,true,phys[3],phys[4],phys[5],phys[6]};
    wt[static_cast<int64_t>(blockIdx.z)*R*H+id]=k1_integrand64<false,false>(a,z,theta,p)*(2*z*z)*weight;
}
__device__ inline F Nval(D p,F dx){
    F e=exp(poly(p,dx));
    return isfinite(e) ? fmin(e,1.) : 0.;
}
__global__ void k1_nodes(const D *c,const F *dy,const F *g,F *vals){
    int i=blockIdx.x*blockDim.x+threadIdx.x, b=blockIdx.y;
    const D *p=c+b*2*(R+2);
    F *v=vals+b*(Z+R);
    if(i<Z) v[i]=Nval(p[i/8],dy[i]);
    else if(i<Z+R) {
        int j=i-Z+1,k=min(j,R-1);
        v[i]=Nval(p[k],g[j]-g[k]);
    }
}
template<int TH> __device__ inline F reduce(F x){
    __shared__ F sums[TH];
    int i=threadIdx.x;
    sums[i]=x;
    __syncthreads();
    #pragma unroll
    for(int k=TH/2;k>0;k/=2){
        if(i<k) sums[i]+=sums[i+k];
        __syncthreads();
    }
    return sums[0];
}
__global__ void k1_sum(const D *c,const F *vals,const F *wt,const I *idx,const F *dx,F *out){
    int b=blockIdx.y, row=blockIdx.x;
    const D *p=c+b*2*(R+2);
    const F *w=wt+static_cast<int64_t>(b)*R*H;
    const F *v=vals+b*(Z+R);
    F nr=v[Z+row], sum=0.;
    for(int j=threadIdx.x;j<H;j+=256){
        int id=row*H+j;
        F nx=Nval(p[idx[id]],dx[id]), ny=v[j/24];
        sum+=w[id]*(nx+ny-nr-nx*ny);
    }
    F total=reduce<256>(sum);
    if(!threadIdx.x)out[b*R+row]=total;
}

// Decode only the offsets once. Use the original query minus its actual
// spline knot to retain cancellation at tiny daughter radii.
__global__ void shifts(const F *geom, I *offset,int m,F h){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<5*m) offset[j]=__double2int_rd(geom[j]/h);
}
__device__ inline F diff(F a,F b){
    if(a==-INFINITY) return -exp(b);
    return a>=b ? -exp(a)*expm1(b-a) : exp(b)*expm1(a-b);
}
// Piecewise polynomial for the *squared* smooth coupling including Nc^2/(8pi^4).
__device__ inline F scale(F logq,const D *tab){
    F t=fma(logq,32.,512.);
    int k=__double2int_rd(t);
    if(k<0 || k>=2048) return NAN;
    F u=(t-k)-.5;
    return poly(tab[2*k],u)+u*u*u*u*poly(tab[2*k+1],u);
}
template<int GROUP>
__global__ void estimates(const F* __restrict__ geo,const I* __restrict__ offset,
        const F* __restrict__ g,const D* __restrict__ coef,const F* __restrict__ logc,
        const D* __restrict__ table,F* partial,int batch,int m,int nblock,int start){
    int j=(blockIdx.x+start)*T+threadIdx.x;
    int parent=blockIdx.y+1,base=blockIdx.z*GROUP;
    int ind[5];
    F dx[5];
    F lr=g[parent],v[12];
    if(j<m){
        #pragma unroll
        for(int i=0;i<12;++i) v[i]=geo[i*m+j];
        #pragma unroll
        for(int i=0;i<5;++i){
            int k=parent+offset[i*m+j];
            ind[i]=k<0 ? R : (k>=R ? R+1 : k);
            dx[i]=lr+v[i]-g[min(max(k,0),R)];
        }
    }
    #pragma unroll 1
    for(int l=0;l<GROUP && l+base<batch;l++){
        int b=base+l;
        F term=0.;
        if(j<m){
            const D *cs=coef+(2*b+1)*(R+2);
            F s[5];
            #pragma unroll
            for(int i=0;i<5;i++)s[i]=poly(cs[ind[i]],dx[i]);
            F a=exp(s[0])*diff(s[1],s[4]+s[3]);
            F bsw=exp(s[2])*diff(s[3],s[4]+s[1]);
            F r4=exp(4*lr);
            F k=(fabs(v[10])/r4>1.e10 && fabs(a)<1.e-10) ? 0. : v[6]*a;
            F sw=(fabs(v[11])/r4>1.e10 && fabs(bsw)<1.e-10) ? 0. : v[7]*bsw;
            F ff=diff(s[2],s[0]);
            F f=-v[8]*exp(s[1])*ff, fs=v[9]*exp(s[3])*ff;
            F sc=scale(logc[b]-(lr+v[5]),table);
            F t2=.5*(k+sw)*sc, tf=.5*(f+fs)*sc;
            term=(isfinite(t2)?t2:0.)+(isfinite(tf)?tf:0.);
        }
        F sum=reduce<T>(term);
        if(!threadIdx.x)partial[(b*R+blockIdx.y)*nblock+blockIdx.x+start]=sum;
        if(GROUP>1)__syncthreads();
    }
}

__global__ void nlo_sum(const F *part,F *out,int nblock,int m){
    F sum=0.;
    for(int i=threadIdx.x;i<nblock;i+=T) sum+=part[blockIdx.x*nblock+i];
    F tot=reduce<T>(sum);
    if(!threadIdx.x)out[blockIdx.x]=tot/m;
}
extern "C" int make_k1(cudaStream_t st,int b,const F *r,const F *g,const F *nodes,const F *phys,
    const F *c2,F *wt,I *idx,F *dx,F *dy){
    k1_table<<<dim3((H+255)/256,R,b),256,0,st>>>(r,g,nodes,phys,c2,wt,idx,dx,dy);
    return cudaGetLastError();
}
extern "C" int make_shift(cudaStream_t st,int m,F h,const F *geom,I *offset){
    shifts<<<(5*m+255)/256,256,0,st>>>(geom,offset,m,h);
    return cudaGetLastError();
}
extern "C" int stage(cudaStream_t st,int b,const F *g,const F *n,D *coef,F *vals,
    const F *wt,const I *idx,const F *dx,const F *dy,F *k1){
    splines<<<dim3(b,2),128,0,st>>>(g,n,coef);
    k1_nodes<<<dim3((Z+R+255)/256,b),256,0,st>>>(coef,dy,g,vals);
    k1_sum<<<dim3(R,b),256,0,st>>>(coef,vals,wt,idx,dx,k1);
    return cudaGetLastError();
}
extern "C" int nlo(cudaStream_t st,int b,int m,int group,const F *g,const D *coef,
     const F *geom,const I *offset,const F *logc,const D *table,F *part,F *out){
    int nblock=(m+T-1)/T;
    for(int start=0;start<nblock;start+=512){
        int count=std::min(512,nblock-start);
        #define LAUNCH(G) estimates<G><<<dim3(count,R,(b+G-1)/G),T,0,st>>>(geom,offset,g,coef,logc,table,part,b,m,nblock,start)
        if(group==1){LAUNCH(1);}
        else if(group==2){LAUNCH(2);}
        else {LAUNCH(4);}
        #undef LAUNCH
    }
    nlo_sum<<<b*R,T,0,st>>>(part,out,nblock,m);
    return cudaGetLastError();
}
