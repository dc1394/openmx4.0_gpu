// SPDX-License-Identifier: GPL-3.0-only
// Native adaptation of findBravais, find_BZ and makeBrillouinPath in OpenMX
// Viewer 1.78, copyright Taisuke Ozaki and Yung-Ting Lee (brillouin.js).
// Paths use the Setyawan-Curtarolo convention, Comput. Mater. Sci. 49, 299 (2010).
#include <openmx/desktop/bandpath.hpp>
#include <algorithm>
#include <limits>
#include <string_view>

namespace openmx::desktop {
namespace {
double angle(Vec3 a, Vec3 b) {
  return std::acos(std::clamp(dot(a,b)/(norm(a)*norm(b)), -1., 1.)) * 180 / pi;
}
bool close(double a, double b) { return std::abs(a-b) < 1e-4; }

struct Metric {
  double a,b,c,alpha,beta,gamma;
  explicit Metric(const Cell &cell) :
    a(norm(cell.a[0])), b(norm(cell.a[1])), c(norm(cell.a[2])),
    alpha(angle(cell.a[1],cell.a[2])), beta(angle(cell.a[2],cell.a[0])), gamma(angle(cell.a[0],cell.a[1])) {}
  bool orthogonal() const { return close(alpha,90) && close(beta,90) && close(gamma,90); }
  bool cubic() const { return orthogonal() && close(a,b) && close(b,c); }
  bool increasing() const { return a < b && b < c && !close(a,b) && !close(b,c); }
};
struct Lattice {
  int priority;
  std::string_view name;
  Metric metric;
};
Lattice classify(const Cell &cell) {
  const auto &[a,b,c] = cell.a;
  const Metric p(cell);
  const Metric face(Cell{{b+c-a, c+a-b, a+b-c}});
  const Metric body(Cell{{b+c, c+a, a+b}});
  if (p.cubic()) return {1,"CUB",p};
  if (face.cubic()) return {2,"FCC",face};
  if (body.cubic()) return {3,"BCC",body};
  if (p.orthogonal() && close(p.a,p.b)) return {4,"TET",p};
  if (body.orthogonal() && close(body.a,body.b)) return {5,body.c<body.a ? "BCT1":"BCT2",body};
  // An orthogonal candidate in the wrong axis order must be retried in a
  // different orientation. Falling through could assign a lower-symmetry path.
  const Lattice unknown{99,{},p};
  if (p.orthogonal()) return p.increasing() ? Lattice{6,"ORC",p} : unknown;
  if (face.orthogonal()) {
    if (!face.increasing()) return unknown;
    const double x = 1/(face.a*face.a), y = 1/(face.b*face.b) + 1/(face.c*face.c);
    return {7,close(x,y) ? "ORCF3" : (x>y ? "ORCF1":"ORCF2"),face};
  }
  if (body.orthogonal()) return body.increasing() ? Lattice{8,"ORCI",body} : unknown;
  if (close(p.a,p.b) && close(p.alpha,90) && close(p.beta,90) && close(p.gamma,120)) return {9,"HEX",p};
  const Metric base(Cell{{a+b,b-a,c}});
  if (base.orthogonal()) return base.a<base.b ? Lattice{10,"ORCC",base} : unknown;
  if (close(p.a,p.b) && close(p.b,p.c) && close(p.alpha,p.beta) && close(p.beta,p.gamma))
    return {11,p.alpha<90 ? "RHL1":"RHL2",p};
  if (close(p.beta,90) && close(p.gamma,90)) return p.alpha<90 ? Lattice{12,"MCL",p} : unknown;
  const Metric monoclinic(Cell{{a-b,a+b,c}});
  const auto reciprocal = cell.reciprocal();
  const Metric k(reciprocal);
  if (close(monoclinic.beta,90) && close(monoclinic.gamma,90)) {
    if (monoclinic.alpha>=90) return unknown;
    if (close(k.gamma,90)) return {13,"MCLC2",monoclinic};
    if (k.gamma>90) return {13,"MCLC1",monoclinic};
    const auto rad = monoclinic.alpha*pi/180;
    const double r = monoclinic.b / monoclinic.a * std::sin(rad);
    const double t = monoclinic.b/monoclinic.c * std::cos(rad) + r*r;
    return {13,close(t,1.) ? "MCLC4" : (t<1 ? "MCLC3":"MCLC5"),monoclinic};
  }
  if (k.alpha>90 && k.beta>90 && close(k.gamma,90)) return {14,"TRI2a",p};
  if (k.alpha<90 && k.beta<90 && close(k.gamma,90)) return {14,"TRI2b",p};
  if (k.gamma>90 && k.alpha>=k.gamma && k.beta>=k.gamma) return {14,"TRI1a",p};
  if (k.gamma<90 && k.alpha<=k.gamma && k.beta<=k.gamma) return {14,"TRI1b",p};
  return unknown;
}
struct Point { const char *label; Vec3 k; };
using Edges = std::vector<std::pair<Point,Point>>;
Edges path_for(const Lattice &type) {
  const auto name = type.name;
  const auto &m = type.metric;
  const double a2=m.a*m.a, b2=m.b*m.b, c2=m.c*m.c;
  const double alpha=m.alpha*pi/180, cosine=std::cos(alpha), sine=std::sin(alpha), sin2=sine*sine;
  if (name == "CUB") {
    const Point G{"G", {0, 0, 0}};
    const Point M{"M", {0.5, 0.5, 0}};
    const Point R{"R", {0.5, 0.5, 0.5}};
    const Point X{"X", {0, 0.5, 0}};
    return {{G, X}, {X, M}, {M, G}, {G, R}, {R, X},
            {M, R}};
  }
  if (name == "FCC") {
    const Point G{"G", {0, 0, 0}};
    const Point K{"K", {0.375, 0.375, 0.75}};
    const Point L{"L", {0.5, 0.5, 0.5}};
    const Point U{"U", {0.625, 0.25, 0.625}};
    const Point W{"W", {0.5, 0.25, 0.75}};
    const Point X{"X", {0.5, 0, 0.5}};
    return {{G, X}, {X, W}, {W, K}, {K, G}, {G, L},
            {L, U}, {U, W}, {W, L}, {L, K}, {U, X}};
  }
  if (name == "BCC") {
    const Point G{"G", {0, 0, 0}};
    const Point H{"H", {0.5, -0.5, 0.5}};
    const Point P{"P", {0.25, 0.25, 0.25}};
    const Point N{"N", {0, 0, 0.5}};
    return {{G, H}, {H, N}, {N, G}, {G, P}, {P, H},
            {P, N}};
  }
  if (name == "TET") {
    const Point G{"G", {0, 0, 0}};
    const Point A{"A", {0.5, 0.5, 0.5}};
    const Point M{"M", {0.5, 0.5, 0}};
    const Point R{"R", {0, 0.5, 0.5}};
    const Point X{"X", {0, 0.5, 0}};
    const Point Z{"Z", {0, 0, 0.5}};
    return {{G, X}, {X, M}, {M, G}, {G, Z}, {Z, R},
            {R, A}, {A, Z}, {X, R}, {M, A}};
  }
  if (name == "BCT1") {
    const double eta = (1+c2/a2)/4.0;
    const Point G{"G", {0, 0, 0}};
    const Point M{"M", {-0.5, 0.5, 0.5}};
    const Point N{"N", {0, 0.5, 0}};
    const Point P{"P", {0.25, 0.25, 0.25}};
    const Point X{"X", {0, 0, 0.5}};
    const Point Z{"Z", {eta, eta, -eta}};
    const Point Z1{"Z1", {-eta, 1.0-eta, eta}};
    return {{G, X}, {X, M}, {M, G}, {G, Z}, {Z, P},
            {P, N}, {N, Z1}, {Z1, M}, {X, P}};
  }
  if (name == "BCT2") {
    const double eta = (1+a2/c2)/4.0;
    const double zeta = a2/c2/2.0;
    const Point G{"G", {0, 0, 0}};
    const Point N{"N", {0, 0.5, 0}};
    const Point P{"P", {0.25, 0.25, 0.25}};
    const Point S{"Sigma", {-eta, eta, eta}};
    const Point S1{"Sigma1", {eta, 1-eta, -eta}};
    const Point X{"X", {0, 0, 0.5}};
    const Point Y{"Y", {-zeta, zeta, 0.5}};
    const Point Y1{"Y1", {0.5, 0.5, -zeta}};
    const Point Z{"Z", {0.5, 0.5, -0.5}};
    return {{G, X}, {X, Y}, {Y, S}, {S, G}, {G, Z},
            {Z, S1}, {S1, N}, {N, P}, {P, Y1}, {Y1, Z},
            {X, P}};
  }
  if (name == "ORC") {
    const Point G{"G", {0, 0, 0}};
    const Point R{"R", {0.5, 0.5, 0.5}};
    const Point S{"S", {0.5, 0.5, 0}};
    const Point T{"T", {0, 0.5, 0.5}};
    const Point U{"U", {0.5, 0, 0.5}};
    const Point X{"X", {0.5, 0, 0}};
    const Point Y{"Y", {0, 0.5, 0}};
    const Point Z{"Z", {0, 0, 0.5}};
    return {{G, X}, {X, S}, {S, Y}, {Y, G}, {G, Z},
            {Z, U}, {U, R}, {R, T}, {T, Z}, {Y, T},
            {U, X}, {S, R}};
  }
  if (name == "ORCF1") {
    const double zeta = (1+a2/b2-a2/c2)/4;
    const double eta = (1+a2/b2+a2/c2)/4;
    const Point G{"G", {0, 0, 0}};
    const Point A{"A", {0.5, 0.5+zeta, zeta}};
    const Point A1{"A1", {0.5, 0.5-zeta, 1-zeta}};
    const Point L{"L", {0.5, 0.5, 0.5}};
    const Point T{"T", {1, 0.5, 0.5}};
    const Point X{"X", {0, eta, eta}};
    const Point X1{"X1", {1, 1-eta, 1-eta}};
    const Point Y{"Y", {0.5, 0, 0.5}};
    const Point Z{"Z", {0.5, 0.5, 0}};
    return {{G, Y}, {Y, T}, {T, Z}, {Z, G}, {G, X},
            {X, A1}, {A1, Y}, {T, X1}, {X, A}, {A, Z},
            {L, G}};
  }
  if (name == "ORCF2") {
    const double eta = (1+a2/b2-a2/c2)/4;
    const double delta = (1+b2/a2-b2/c2)/4;
    const double phi = (1+c2/b2-c2/a2)/4;
    const Point G{"G", {0, 0, 0}};
    const Point C{"C", {0.5, 0.5-eta, 1-eta}};
    const Point C1{"C1", {0.5, 0.5+eta, eta}};
    const Point D{"D", {0.5-delta, 0.5, 1-delta}};
    const Point D1{"D1", {0.5+delta, 0.5, delta}};
    const Point L{"L", {0.5, 0.5, 0.5}};
    const Point H{"H", {1-phi, 0.5-phi, 0.5}};
    const Point H1{"H1", {phi, 0.5+phi, 0.5}};
    const Point X{"X", {0, 0.5, 0.5}};
    const Point Y{"Y", {0.5, 0, 0.5}};
    const Point Z{"Z", {0.5, 0.5, 0}};
    return {{G, Y}, {Y, C}, {C, D}, {D, X}, {X, G},
            {G, Z}, {Z, D1}, {D1, H}, {H, C}, {C1, Z},
            {X, H1}, {H, Y}, {L, G}};
  }
  if (name == "ORCF3") {
    const double zeta = (1+a2/b2-a2/c2)/4;
    const double eta = (1+a2/b2+a2/c2)/4;
    const Point G{"G", {0, 0, 0}};
    const Point A{"A", {0.5, 0.5+zeta, zeta}};
    const Point A1{"A1", {0.5, 0.5-zeta, 1-zeta}};
    const Point L{"L", {0.5, 0.5, 0.5}};
    const Point T{"T", {1, 0.5, 0.5}};
    const Point X{"X", {0, eta, eta}};
    const Point Y{"Y", {0.5, 0, 0.5}};
    const Point Z{"Z", {0.5, 0.5, 0}};
    return {{G, Y}, {Y, T}, {T, Z}, {Z, G}, {G, X},
            {X, A1}, {A1, Y}, {X, A}, {A, Z}, {L, G}};
  }
  if (name == "ORCI") {
    const double zeta = (1+a2/c2)/4;
    const double delta = (b2-a2)/c2/4;
    const double eta = (1+b2/c2)/4;
    const double mu = (a2+b2)/c2/4;
    const Point G{"G", {0, 0, 0}};
    const Point L{"L", {-mu, mu, 0.5-delta}};
    const Point L1{"L1", {mu, -mu, 0.5+delta}};
    const Point R{"R", {0, 0.5, 0}};
    const Point S{"S", {0.5, 0, 0}};
    const Point T{"T", {0, 0, 0.5}};
    const Point W{"W", {0.25, 0.25, 0.25}};
    const Point X{"X", {-zeta, zeta, zeta}};
    const Point X1{"X1", {zeta, 1-zeta, -zeta}};
    const Point Y{"Y", {eta, -eta, eta}};
    const Point Y1{"Y1", {1-eta, eta, -eta}};
    const Point Z{"Z", {0.5, 0.5, -0.5}};
    return {{G, X}, {X, L}, {L, T}, {T, W}, {W, R},
            {R, X1}, {X1, Z}, {Z, G}, {G, Y}, {Y, S},
            {S, W}, {L1, Y}, {Y1, Z}};
  }
  if (name == "ORCC") {
    const double zeta = (1+a2/b2)/4;
    const Point G{"G", {0, 0, 0}};
    const Point A{"A", {zeta, zeta, 0.5}};
    const Point A1{"A1", {-zeta, 1-zeta, 0.5}};
    const Point R{"R", {0, 0.5, 0.5}};
    const Point S{"S", {0, 0.5, 0}};
    const Point T{"T", {-0.5, 0.5, 0.5}};
    const Point X{"X", {zeta, zeta, 0}};
    const Point X1{"X1", {-zeta, 1-zeta, 0}};
    const Point Y{"Y", {-0.5, 0.5, 0}};
    const Point Z{"Z", {0, 0, 0.5}};
    return {{G, X}, {X, S}, {S, R}, {R, A}, {A, Z},
            {Z, G}, {G, Y}, {Y, X1}, {X1, A1}, {A1, T},
            {T, Y}, {Z, T}};
  }
  if (name == "HEX") {
    const Point G{"G", {0, 0, 0}};
    const Point A{"A", {0, 0, 0.5}};
    const Point H{"H", {0.3333333333333333, 0.3333333333333333, 0.5}};
    const Point K{"K", {0.3333333333333333, 0.3333333333333333, 0}};
    const Point L{"L", {0.5, 0, 0.5}};
    const Point M{"M", {0.5, 0, 0}};
    return {{G, M}, {M, K}, {K, G}, {G, A}, {A, L},
            {L, H}, {H, A}, {L, M}, {K, H}};
  }
  if (name == "RHL1") {
    const double eta = (1+4*cosine)/(2+4*cosine);
    const double nu = 0.75-eta/2;
    const Point G{"G", {0, 0, 0}};
    const Point B{"B", {eta, 0.5, 1-eta}};
    const Point B1{"B1", {0.5, 1-eta, eta-1}};
    const Point F{"F", {0.5, 0.5, 0}};
    const Point L{"L", {0.5, 0, 0}};
    const Point P{"P", {eta, nu, nu}};
    const Point P1{"P1", {1-nu, 1-nu, 1-eta}};
    const Point Q{"Q", {1-nu, nu, 0}};
    const Point X{"X", {nu, 0, -nu}};
    const Point Z{"Z", {0.5, 0.5, 0.5}};
    return {{G, L}, {L, B1}, {B, Z}, {Z, G}, {G, X},
            {B, Z}, {Z, G}, {G, X}, {Q, F}, {F, P1},
            {P1, Z}, {L, P}};
  }
  if (name == "RHL2") {
    const double eta = 0.5/std::pow(std::tan(alpha/2), 2);
    const double nu = 0.75-eta/2;
    const Point G{"G", {0, 0, 0}};
    const Point F{"F", {0.5, -0.5, 0}};
    const Point L{"L", {0.5, 0, 0}};
    const Point P{"P", {1-nu, -nu, 1-nu}};
    const Point P1{"P1", {nu, nu-1, nu-1}};
    const Point Q{"Q", {eta, eta, eta}};
    const Point Q1{"Q1", {1-eta, -eta, -eta}};
    const Point Z{"Z", {0.5, -0.5, 0.5}};
    return {{G, P}, {P, Z}, {Z, Q}, {Q, G}, {G, F},
            {F, P1}, {P1, Q1}, {Q1, L}, {L, Z}};
  }
  if (name == "MCL") {
    const double eta = (1-cosine*m.b/m.c)/sin2/2;
    const double nu = 0.5 - eta*cosine*m.c/m.b;
    const Point G{"G", {0, 0, 0}};
    const Point A{"A", {0.5, 0.5, 0}};
    const Point C{"C", {0, 0.5, 0.5}};
    const Point D{"D", {0.5, 0, 0.5}};
    const Point E{"E", {0.5, 0.5, 0.5}};
    const Point H{"H", {0, eta, 1-nu}};
    const Point H1{"H1", {0, 1-eta, nu}};
    const Point M{"M", {0.5, eta, 1-nu}};
    const Point M1{"M1", {0.5, 1-eta, nu}};
    const Point X{"X", {0, 0.5, 0}};
    const Point Y{"Y", {0, 0, 0.5}};
    const Point Z{"Z", {0.5, 0, 0}};
    return {{G, Y}, {Y, H}, {H, C}, {C, E}, {E, M1},
            {M1, A}, {A, X}, {X, H1}, {M, D}, {D, Z},
            {Y, D}};
  }
  if (name == "MCLC1") {
    const double zeta = (2-cosine*m.b/m.c)/sin2/4;
    const double eta = 0.5+2*zeta*cosine*m.c/m.b;
    const double psi = 0.75-a2/(4*b2*sin2);
    const double phi = psi+(0.75-psi)*cosine*m.b/m.c;
    const Point G{"G", {0, 0, 0}};
    const Point N{"N", {0.5, 0, 0}};
    const Point F{"F", {1-zeta, 1-zeta, 1-eta}};
    const Point F1{"F1", {zeta, zeta, eta}};
    const Point I{"I", {phi, 1-phi, 0.5}};
    const Point I1{"I1", {1-phi, phi-1, 0.5}};
    const Point L{"L", {0.5, 0.5, 0.5}};
    const Point M{"M", {0.5, 0, 0.5}};
    const Point X{"X", {1-psi, psi-1, 0}};
    const Point X1{"X1", {psi, 1-psi, 0}};
    const Point Y{"Y", {0.5, 0.5, 0}};
    const Point Z{"Z", {0, 0, 0.5}};
    return {{G, Y}, {Y, F}, {F, L}, {L, I}, {I1, Z},
            {Z, F1}, {Y, X1}, {X, G}, {G, N}, {M, G}};
  }
  if (name == "MCLC2") {
    const double zeta = (2-cosine*m.b/m.c)/sin2/4;
    const double eta = 0.5+2*zeta*cosine*m.c/m.b;
    const double psi = 0.75-a2/(4*b2*sin2);
    const double phi = psi+(0.75-psi)*cosine*m.b/m.c;
    const Point G{"G", {0, 0, 0}};
    const Point N{"N", {0.5, 0, 0}};
    const Point F{"F", {1-zeta, 1-zeta, 1-eta}};
    const Point F1{"F1", {zeta, zeta, eta}};
    const Point I{"I", {phi, 1-phi, 0.5}};
    const Point I1{"I1", {1-phi, phi-1, 0.5}};
    const Point L{"L", {0.5, 0.5, 0.5}};
    const Point M{"M", {0.5, 0, 0.5}};
    const Point Y{"Y", {0.5, 0.5, 0}};
    const Point Z{"Z", {0, 0, 0.5}};
    return {{G, Y}, {Y, F}, {F, L}, {L, I}, {I1, Z},
            {Z, F1}, {N, G}, {G, M}};
  }
  if (name == "MCLC3") {
    const double mu = (1+b2/a2)/4;
    const double delta = m.b*m.c*cosine/a2/2;
    const double zeta = mu-0.25+(1-cosine*m.b/m.c)/sin2/4;
    const double eta = 0.5+2*zeta*cosine*m.c/m.b;
    const double phi = 1+zeta-2*mu;
    const double psi = eta-2*delta;
    const Point G{"G", {0, 0, 0}};
    const Point F{"F", {1-phi, 1-phi, 1-psi}};
    const Point F1{"F1", {phi, phi-1, psi}};
    const Point H{"H", {zeta, zeta, eta}};
    const Point H1{"H1", {1-zeta, -zeta, 1-eta}};
    const Point I{"I", {0.5, -0.5, 0.5}};
    const Point M{"M", {0.5, 0, 0.5}};
    const Point N{"N", {0.5, 0, 0}};
    const Point X{"X", {0.5, -0.5, 0}};
    const Point Y{"Y", {mu, mu, delta}};
    const Point Y1{"Y1", {1-mu, -mu, -delta}};
    const Point Z{"Z", {0, 0, 0.5}};
    return {{G, Y}, {Y, F}, {F, H}, {H, Z}, {Z, I},
            {I, F1}, {H1, Y1}, {Y1, X}, {X, G}, {G, N},
            {M, G}};
  }
  if (name == "MCLC4") {
    const double mu = (1+b2/a2)/4;
    const double delta = m.b*m.c*cosine/a2/2;
    const double zeta = mu-0.25+(1-cosine*m.b/m.c)/sin2/4;
    const double eta = 0.5+2*zeta*cosine*m.c/m.b;
    const double phi = 1+zeta-2*mu;
    const double psi = eta-2*delta;
    const Point G{"G", {0, 0, 0}};
    const Point F{"F", {1-phi, 1-phi, 1-psi}};
    const Point H{"H", {zeta, zeta, eta}};
    const Point H1{"H1", {1-zeta, -zeta, 1-eta}};
    const Point I{"I", {0.5, -0.5, 0.5}};
    const Point M{"M", {0.5, 0, 0.5}};
    const Point N{"N", {0.5, 0, 0}};
    const Point X{"X", {0.5, -0.5, 0}};
    const Point Y{"Y", {mu, mu, delta}};
    const Point Y1{"Y1", {1-mu, -mu, -delta}};
    const Point Z{"Z", {0, 0, 0.5}};
    return {{G, Y}, {Y, F}, {F, H}, {H, Z}, {Z, I},
            {H1, Y1}, {Y1, X}, {X, G}, {G, N}, {M, G}};
  }
  if (name == "MCLC5") {
    const double zeta = (b2/a2+(1-cosine*m.b/m.c)/sin2)/4;
    const double eta = 0.5 + 2*zeta*cosine*m.c/m.b;
    const double mu = eta/2 + b2/a2/4 - cosine*m.b*m.c/a2/2;
    const double nu = 2*mu-zeta;
    const double omega = (4*nu-1-sin2*b2/a2)*m.c/(2*m.b*cosine);
    const double delta = zeta*m.c*cosine/m.b + omega/2 - 0.25;
    const double rho = 1-zeta*a2/b2;
    const Point G{"G", {0, 0, 0}};
    const Point F{"F", {nu, nu, omega}};
    const Point F1{"F1", {1-nu, 1-nu, 1-omega}};
    const Point H{"H", {zeta, zeta, eta}};
    const Point H1{"H1", {1-zeta, -zeta, 1-eta}};
    const Point I{"I", {rho, 1-rho, 0.5}};
    const Point I1{"I1", {1-rho, rho-1, 0.5}};
    const Point L{"L", {0.5, 0.5, 0.5}};
    const Point M{"M", {0.5, 0, 0.5}};
    const Point N{"N", {0.5, 0, 0}};
    const Point X{"X", {0.5, -0.5, 0}};
    const Point Y{"Y", {mu, mu, delta}};
    const Point Y1{"Y1", {1-mu, -mu, -delta}};
    const Point Z{"Z", {0, 0, 0.5}};
    return {{G, Y}, {Y, F}, {F, L}, {L, I}, {I1, Z},
            {Z, H}, {H, F1}, {H1, Y1}, {Y1, X}, {X, G},
            {G, N}, {M, G}};
  }
  if (name == "TRI1a" || name == "TRI2a") {
    const Point G{"G", {0, 0, 0}};
    const Point L{"L", {0.5, 0.5, 0}};
    const Point M{"M", {0, 0.5, 0.5}};
    const Point N{"N", {0.5, 0, 0.5}};
    const Point R{"R", {0.5, 0.5, 0.5}};
    const Point X{"X", {0.5, 0, 0}};
    const Point Y{"Y", {0, 0.5, 0}};
    const Point Z{"Z", {0, 0, 0.5}};
    return {{X, G}, {G, Y}, {L, G}, {G, Z}, {N, G},
            {G, M}, {R, G}};
  }
  if (name == "TRI1b" || name == "TRI2b") {
    const Point G{"G", {0, 0, 0}};
    const Point L{"L", {0.5, -0.5, 0}};
    const Point M{"M", {0, 0, 0.5}};
    const Point N{"N", {-0.5, -0.5, 0.5}};
    const Point R{"R", {0, -0.5, 0.5}};
    const Point X{"X", {0, -0.5, 0}};
    const Point Y{"Y", {0.5, 0, 0}};
    const Point Z{"Z", {-0.5, 0, 0.5}};
    return {{X, G}, {G, Y}, {L, G}, {G, Z}, {N, G},
            {G, M}, {R, G}};
  }
  return {};
}
} // namespace

SuggestedBandPath viewer_band_path(const Cell &cell) {
  if (!cell.valid()) throw std::runtime_error("有効な単位格子が必要です。");
  // Signed permutations are ordered as in find_BZ. For a tie, keep the
  // first orientation so equivalent axes get reproducible labels.
  static constexpr int orientations[][3] = {
    {1,2,3},{1,3,-2},{1,-2,-3},{1,-3,2},{-1,2,-3},{-1,3,2},{-1,-2,3},{-1,-3,-2},
    {2,1,-3},{2,3,1},{2,-1,3},{2,-3,-1},{-2,1,3},{-2,3,-1},{-2,-1,-3},{-2,-3,1},
    {3,1,2},{3,2,-1},{3,-1,-2},{3,-2,1},{-3,1,-2},{-3,2,1},{-3,-1,2},{-3,-2,-1}
  };
  Lattice best{99,{},Metric(cell)};
  Cell chosen;
  for (const auto &axes : orientations) {
    Cell trial;
    for (int i=0; i<3; ++i) trial.a[i] = cell.a[std::abs(axes[i])-1] * (axes[i] > 0 ? 1. : -1.);
    const auto candidate = classify(trial);
    if (candidate.priority < best.priority) {
      chosen = trial;
      best = candidate;
    }
  }
  SuggestedBandPath result{std::string(best.name), {}};
  if (best.name.empty()) return result;
  const auto basis = chosen.reciprocal(), original = cell.reciprocal();
  for (const auto &[first,last] : path_for(best)) {
    const auto from = basis.cartesian(first.k), to = basis.cartesian(last.k);
    const double intervals = norm(to-from)/(2*pi*0.006);
    if (!std::isfinite(intervals) || intervals > std::numeric_limits<int>::max())
      throw std::runtime_error("バンド経路の点数が範囲外です。");
    result.segments.push_back({std::max(2, int(std::lround(intervals))), original.fractional(from),
                              original.fractional(to), first.label, last.label});
  }
  return result;
}
} // namespace openmx::desktop
