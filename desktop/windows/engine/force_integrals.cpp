// SPDX-License-Identifier: GPL-3.0-or-later
#include "windows_forces.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <exception>
#include <vector>

namespace {
using Buffer=std::vector<double>;
bool launch(OpenMXWindowsStage stage,const OpenMXForceTask &q,int items,const Buffer &in,Buffer &out) {
    return openmx_windows_force_items(stage,&q,items,in.data(),in.size(),out.data(),out.size());
}
template<class F> void append(Buffer &in,OpenMXForceTask &q,int plane,int rows,int cols,F value) {
    q.offset[plane]=in.size();
    for(int r=0;r<rows;++r) for(int c=0;c<cols;++c) in.push_back(value(r,c));
}
// 3 x N derivative matrix times the N weights, in bounded FP64 blocks.
// Commit only after every block for this atom has supplied a result.
bool xyz(OpenMXWindowsStage stage,size_t n,const double *weight,const double *const v[3],double sum[3]) {
    if(!n || !openmx_windows_stage_enabled(stage)) return false;
    Buffer a;
    for(size_t i=0;i<n;) {
        const int k=int(std::min<size_t>(n-i,32768)); a.resize(size_t(k)*3);
        for(int j=0;j<k;++j) for(int ax=0;ax<3;++ax) a[size_t(j)*3+ax]=v[ax][i+j];
        double block[3];
        if(!openmx_windows_product(stage,3,1,k,a.data(),3,weight+i,k,block,3))return false;
        for(int ax=0;ax<3;++ax)sum[ax]+=block[ax];
        i+=k;
    }
    return true;
}
}
extern "C" void openmx_windows_force_reduce(OpenMXWindowsStage stage,int atoms,const size_t *offset,
    const double *w,const double *x,const double *y,const double *z,double *fx,double *fy,double *fz) {
    fx[0]=fy[0]=fz[0]=0;
    for(int atom=0;atom<atoms;++atom) {
        const auto first=offset[atom],n=offset[atom+1]-first;
        double sum[3]={}; bool used=false;
        if(n) {
            const double *v[]={x+first,y+first,z+first};
            try {used=xyz(stage,n,w+first,v,sum);} catch(const std::exception &) {}
            if(!used) {
                std::fill_n(sum,3,0.0);
                for(size_t i=0;i<n;++i) for(int ax=0;ax<3;++ax)sum[ax]+=w[first+i]*v[ax][i];
            }
        }
        fx[atom+1]=sum[0]; fy[atom+1]=sum[1]; fz[atom+1]=sum[2];
        if(used)openmx_windows_stage_used(stage);
    }
}
extern "C" int openmx_windows_force_grid(const OpenMXForceGridPair *p,double sums[3]) try {
    if(!openmx_windows_stage_enabled(OMX_F3) || p->rows<=0 || p->columns<=0 || p->points<=0) return 0;
    OpenMXForceTask q{}; q.op=OMX_GRID_TRACE;q.rows=p->rows;q.cols=p->columns;q.spins=p->spins;
    Buffer in,out;
    for(int s=0;s<p->spins;++s)for(int i=0;i<p->rows;++i)
        in.insert(in.end(),p->density[s][i],p->density[s][i]+p->columns);
    const size_t header=in.size(); double sum[3]={};
    for(int first=0;first<p->points;) {
        const int n=std::min(1024,p->points-first);in.resize(header);out.resize(size_t(n)*3);
        append(in,q,1,n,p->columns,[&](int i,int j){const int point=first+i;return p->neighbor_rows[p->neighbor?p->neighbor[point]:point][j];});
        append(in,q,2,n,p->rows*3,[&](int i,int j){return p->derivative[p->center[first+i]][j/3][j%3];});
        append(in,q,3,n,p->spins,[&](int i,int s){return p->potential[s][p->center[first+i]];});
        if(!launch(OMX_F3,q,n,in,out))return 0;
        for(int i=0;i<n;++i)for(int ax=0;ax<3;++ax)sum[ax]+=out[size_t(i)*3+ax];
        first+=n;
    }
    for(int ax=0;ax<3;++ax)sums[ax]+=sum[ax];
    openmx_windows_stage_used(OMX_F3);return 1;
} catch(const std::exception &) {return 0;}

extern "C" int openmx_windows_force_vna(const OpenMXForceVnaBlock *p) try {
    if(!openmx_windows_stage_enabled(OMX_F4)) return 0;
    OpenMXForceTask q{};q.op=OMX_VNA_PROJECTOR;q.rows=p->rows;q.cols=p->columns;q.points=p->projectors;
    q.terms=p->terms;q.fp32=p->fp32;
    if(q.rows<1 || q.cols<1 || q.points<1 || q.rows>INT_MAX/q.cols)return 0;
    Buffer in,out(size_t(q.rows)*q.cols*3);
    auto plane=[&](int slot,bool row,int comp,const float *const *raw) {
        append(in,q,slot,row?q.rows:q.cols,q.points,[&](int r,int k) {
            if(p->lanes && (row==bool(p->lanes_rows)))
                return p->lanes->planes[(size_t(comp)*q.points+k)*p->lanes->pad+r];
            return raw[r][k];
        });
    };
    for(int ax=0;ax<3;++ax)plane(ax,true,ax,p->derivative[ax]);
    plane(3,false,0,p->value);
    if(q.terms==2) {
        plane(4,true,3,p->row_value);
        for(int ax=0;ax<3;++ax)plane(5+ax,false,1+ax,p->column_derivative[ax]);
    }
    if(!launch(OMX_F4,q,q.rows*q.cols,in,out))return 0;
    for(int m=0;m<q.rows;++m)for(int n=0;n<q.cols;++n)for(int ax=0;ax<3;++ax)
        p->output[ax][p->lanes_rows?size_t(n)*p->output_stride+m:size_t(m)*p->output_stride+n]=out[(size_t(m)*q.cols+n)*3+ax];
    openmx_windows_stage_used(OMX_F4);return 1;
} catch(const std::exception &) {return 0;}

extern "C" int openmx_windows_force_spin(const OpenMXForceSpinTrace *p,double sums[3]) try {
    const auto stage=openmx_windows_stage_enabled(OMX_F2)?OMX_F2:OMX_FHNL;
    if(!openmx_windows_stage_enabled(stage) || p->rows<1 || p->columns<1)return 0;
    const size_t n=size_t(p->rows)*p->columns;
    const int terms=p->spinor?6:p->spin?2:1;
    if(n>size_t(INT_MAX)/terms) return 0;
    Buffer a(3*n*terms),b(n*terms);
    for(int i=0;i<p->rows;++i)for(int j=0;j<p->columns;++j) {
        const size_t ix=size_t(i)*p->columns+j;
        for(int t=0;t<terms;++t) {
            const size_t col=ix*terms+t;
            const int spin=p->spinor?t/2:t;
            if(!p->spinor)b[col]=p->density[spin][ix]*p->prefactor;
            else if(t<4)b[col]=t%2?-p->imaginary[spin][ix]:p->density[spin][ix];
            else b[col]=(t==4?2.0:-2.0)*p->density[t-2][ix];
            for(int ax=0;ax<3;++ax) {
                const auto h=p->derivative[ax][(size_t(spin)*p->derivative_rows+i)*p->derivative_stride+j];
                a[col*3+ax]=p->spinor && t%2?h.i:h.r;
            }
        }
    }
    double tmp[3];
    if(!openmx_windows_product(stage,3,1,int(n*terms),a.data(),3,b.data(),int(n*terms),tmp,3))return 0;
    for(int ax=0;ax<3;++ax)sums[ax]+=tmp[ax];
    openmx_windows_stage_used(stage);return 1;
} catch(const std::exception &) {return 0;}

extern "C" int openmx_windows_force_ions(int count,int atom,const int *neighbors,const int *cells,const int *species,
        const double *charge,const double *dist,double *const *positions,double *const *images,double sums[4]) try {
    if(count<=0 || !openmx_windows_stage_enabled(OMX_F6))return 0;
    OpenMXForceTask q{};q.op=OMX_ION_PAIRS;
    Buffer in(size_t(count)*5),out(size_t(count)*4);
    for(int i=0;i<count;++i) {
        int h=i+1,g=neighbors[h];double *v=in.data()+size_t(i)*5;
        v[0]=charge[species[atom]]*charge[species[g]];v[1]=dist[h];
        for(int ax=0;ax<3;++ax)v[2+ax]=positions[atom][1+ax]-positions[g][1+ax]-images[cells[h]][1+ax];
    }
    if(!launch(OMX_F6,q,count,in,out))return 0;
    std::fill_n(sums,4,0.0);
    for(int i=0;i<count;++i)for(int ax=0;ax<4;++ax)sums[ax]+=out[size_t(i)*4+ax];
    openmx_windows_stage_used(OMX_F6);return 1;
} catch(const std::exception &) {return 0;}

extern "C" int openmx_windows_force_neutral(int count,int mesh,int derivative,double separation,double charge,
    double origin_a,double origin_b,const double *xv,const double *rv,const double *vh,const double *const grid[5],double sums[2]) try {
    if(!openmx_windows_stage_enabled(OMX_F7) || count<=0 || mesh<6)return 0;
    OpenMXForceTask q{};q.op=OMX_NEUTRAL_POINTS;q.cols=mesh;q.derivative=derivative;q.separation=separation;
    q.charge=charge;q.origin_a=origin_a;q.origin_b=origin_b;
    Buffer in(xv,xv+mesh),out;
    q.offset[1]=in.size();in.insert(in.end(),rv,rv+mesh);
    q.offset[2]=in.size();in.insert(in.end(),vh,vh+mesh+2);
    const auto header=in.size();double sum=0,slope=0;
    for(int first=0;first<count;) {
        const int n=std::min(8192,count-first);
        in.resize(header);out.resize(size_t(n)*2);
        append(in,q,3,n,5,[&](int i,int c){return grid[c][first+i];});
        if(!launch(OMX_F7,q,n,in,out))return 0;
        for(int i=0;i<n;++i){sum+=out[size_t(i)*2];slope+=out[size_t(i)*2+1];}
        first+=n;
    }
    sums[0]=sum;sums[1]=slope;
    openmx_windows_stage_used(OMX_F7);return 1;
} catch(const std::exception &) {return 0;}
