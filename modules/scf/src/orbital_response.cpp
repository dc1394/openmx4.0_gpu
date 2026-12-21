#include <openmx/scf/orbital_response.h>
#include "prediction.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace {
constexpr int pairs=OPENMX_RESPONSE_ROWS-1;
using Vector=std::array<double,OPENMX_ORBITAL_TERMS>;
using Small=std::array<double,pairs>;
using Matrix=std::array<Small,pairs>;

int tri(int i, int j) { return i*(i+1)/2+j; }
int x(int k) { return 3+2*k; }
int y(int k) { return 4+2*k; }

void project(const OpenMXScfOrbitalRow& h, int column, int rows, int depth,
             const double* coefficients, Vector& v)
{
  v[0]=h.r[0][column];
  v[1]=v[2]=0;
  for (int i=0; i<rows; ++i) {
    v[1]+=coefficients[i]*(h.x[i][column]-h.x[0][column]);
    v[2]+=coefficients[i]*h.r[i][column];
  }
  for (int k=0; k<depth-1; ++k) {
    v[x(k)]=h.x[k][column]-h.x[k+1][column];
    v[y(k)]=h.r[k][column]-h.r[k+1][column];
  }
}

// Cholesky solve for both directions, regularized in the original metric.
bool solve(Matrix& a, Small& first, Small& second, int n)
{
  for (int i=0; i<n; ++i) {
    for (int j=0; j<=i; ++j) {
      double v=a[i][j];
      for (int k=0; k<j; ++k) v-=a[i][k]*a[j][k];
      if (i==j && !(v>0 && std::isfinite(v))) return false;
      a[i][j]=i==j ? std::sqrt(v) : v/a[j][j];
    }
  }
  for (Small* b : {&first,&second}) {
    for (int i=0; i<n; ++i) {
      for (int j=0; j<i; ++j) (*b)[i]-=a[i][j]*(*b)[j];
      (*b)[i]/=a[i][i];
    }
    for (int i=n-1; i>=0; --i) {
      for (int j=i+1; j<n; ++j) (*b)[i]-=a[j][i]*(*b)[j];
      (*b)[i]/=a[i][i];
    }
  }
  return true;
}

double dot(const double* g, const Vector& a, const Vector& b, int terms)
{
  double sum=0;
  for (int i=0; i<terms; ++i) {
    for (int j=0; j<i; ++j) sum+=g[tri(i,j)]*(a[i]*b[j]+a[j]*b[i]);
    sum+=g[tri(i,i)]*a[i]*b[i];
  }
  return sum;
}
}

extern "C" void openmx_scf_orbital_row(const OpenMXScfOrbitalRow* up, const OpenMXScfOrbitalRow* down,
    int columns, int rows, int depth, const double* c, double metric,
    int site, int transverse, int imaginary, double* s)
{
  if (depth<1 || depth>OPENMX_RESPONSE_ROWS || rows<depth || rows>OPENMX_RESPONSE_HISTORY ||
      !up || !c || !(metric>=0)) {
    s[0]=std::numeric_limits<double>::quiet_NaN();
    return;
  }
  Vector u{},d{};
  const int terms=3+2*(depth-1);
  for (int k=0; k<columns; ++k) {
    project(*up,k,rows,depth,c,u);
    if (down) project(*down,k,rows,depth,c,d);
    for (int i=0; i<terms; ++i) {
      for (int j=0; j<=i; ++j) {
        const int index=tri(i,j);
        const double q=metric*(u[i]*u[j]+d[i]*d[j]);
        s[index]+=q;
        if (site) s[OPENMX_ORBITAL_SITE*OPENMX_ORBITAL_TRIANGLE+index]+=q;
        if (imaginary) s[OPENMX_ORBITAL_IMAGINARY*OPENMX_ORBITAL_TRIANGLE+index]+=q;
        if (transverse || down) {
          const double spin=down ? 0.5*metric*(u[i]-d[i])*(u[j]-d[j]) : q;
          s[OPENMX_ORBITAL_MAGNETIC*OPENMX_ORBITAL_TRIANGLE+index]+=spin;
        }
      }
    }
  }
}

extern "C" OpenMXScfOrbitalPrediction openmx_scf_orbital_predict(OpenMXAdaptiveScf* a, int history,
    int rows, const double* c, double nominal, int spinor, const double* s)
{
  OpenMXScfOrbitalPrediction out{};
  out.prediction.alpha=out.prediction.candidate=out.prediction.alpha_m=out.prediction.candidate_m=nominal;
  if (!a || !a->mode || !s || rows<2 || rows>OPENMX_RESPONSE_HISTORY) return out;
  const int depth=openmx_scf_adaptive_depth(a,history,rows);
  const int terms=3+2*(depth-1);
  Matrix gram{};
  Small shift{},correction{};
  double trace=0;
  int indices[pairs]{};
  // H is mixed before the solve. Its newest residual came from step-1.
  auto noise=[&](int j) {
    const int solve_id=a->step-1-j;
    return solve_id>0 ? a->errors[solve_id%OPENMX_RESPONSE_ERRORS] : 0.0;
  };
  for (int k=0; k<depth-1; ++k) {
    const double threshold=5*(noise(k)+noise(k+1));
    if (s[tri(y(k),y(k))]<=threshold*threshold || !(s[tri(x(k),x(k))]>0)) continue;
    const int i=out.pairs++;
    indices[i]=k;
    shift[i]=s[tri(x(k),1)];
    correction[i]=s[tri(x(k),2)];
    for (int j=0; j<=i; ++j) gram[i][j]=s[tri(x(k),x(indices[j]))];
    trace+=gram[i][i];
  }
  for (int i=0; i<out.pairs; ++i) gram[i][i]+=1.e-3*trace+1.e-28;
  if (!solve(gram,shift,correction,out.pairs)) return out;

  // D = I - (Y + X)(X^T Q X + lambda I)^-1 X^T Q. Only the
  // coefficients of u and v in the projected basis are needed.
  Vector u{},v{};
  u[0]=1; u[1]=-1; v[2]=1;
  for (int i=0; i<out.pairs; ++i) {
    u[x(indices[i])]=u[y(indices[i])]=shift[i];
    v[x(indices[i])]=v[y(indices[i])]=-correction[i];
  }
  double t[OPENMX_RESPONSE_SUMS]={};
  double alpha=nominal;
  struct Constraint {
    double uu,uv,vv,limit;
    bool allows(double width) const {
      const double q=uu+width*(width*vv-2*uv);
      return std::isfinite(q) && std::isfinite(limit) && q<=limit;
    }
  };
  Constraint constraints[OPENMX_ORBITAL_GROUPS]{};
  const bool interval=a->experiment.orbital_interval!=0;
  if (interval) out.lower=0.5*nominal;
  for (int group=0; group<OPENMX_ORBITAL_GROUPS; ++group) {
    const double* g=s+OPENMX_ORBITAL_TRIANGLE*group;
    out.residual[group]=std::sqrt(std::max(g[0],0.0));
    const double uu=dot(g,u,u,terms), uv=dot(g,u,v,terms), vv=dot(g,v,v,terms);
    if (group==OPENMX_ORBITAL_ALL) {
      t[OPENMX_R2]=g[0]; t[OPENMX_U2]=uu; t[OPENMX_UV]=uv; t[OPENMX_V2]=vv;
      if (vv>1.e-30) alpha=std::clamp(uv/vv,0.05,1.0);
    } else {
      const double base=uu+nominal*(nominal*vv-2*uv);
      auto& test=constraints[group];
      test={uu,uv,vv,1.21*std::max(g[0],base)+1.e-28};
      if (!interval) {
        if (!test.allows(alpha)) out.veto=group;
      } else if (!test.allows(nominal) || !(vv>=0)) {
        out.veto=group;
      } else if (!test.allows(out.lower)) {
        // Each convex sublevel set contains nominal. Intersect it with
        // the previous interval, keeping the feasible endpoint at every
        // bisection (also handles a nearly linear group).
        double left=out.lower,right=nominal;
        for (int j=0;j<54;++j) {
          const double mid=left+0.5*(right-left);
          if (test.allows(mid)) right=mid;
          else left=mid;
        }
        out.lower=right;
      }
    }
  }
  // With identical starting Hamiltonians the identity prior can predict
  // a zero residual for an undamped step. Wait for a measured secant.
  if (!out.pairs || out.veto) t[OPENMX_BAD_RESPONSE]=1;
  // One direction cannot distinguish longitudinal and transverse spin
  // response. Keep fitting the model, but wait for a second secant and
  // leave small spinor residuals to the native Pulay update.
  const bool hold=spinor && (out.pairs<2 ||
      out.residual[OPENMX_ORBITAL_ALL]<=a->release_ratio*a->initial);
  out.prediction=openmx::scf::predict(a,history,rows,c,nominal,hold,t,out.lower);
  if (interval && !out.veto) {
    // Recheck the actual step after damping and all history safeguards.
    for (int group=1;group<OPENMX_ORBITAL_GROUPS;++group) {
      if (!constraints[group].allows(out.prediction.alpha)) {
        out.veto=group;
        auto& p=out.prediction;
        p.alpha=p.alpha_m=nominal;
        p.prediction=p.nominal_prediction;
        p.fallback=1;
        a->previous_prediction=p.prediction;
        a->plan={};  // DIISH never controls OA
        a->depth=1;
        break;
      }
    }
  }
  return out;
}
