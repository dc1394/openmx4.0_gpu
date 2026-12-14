#include <openmx/exx/exchange.hpp>

#include <algorithm>
#include <climits>
#include <limits>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace openmx::exx {
namespace {

// The arrays of a system must fit together, and both neighbour lists of an
// atom must begin with the atom itself: the code below takes the first
// columns of the T blocks of an atom as the columns of that atom.
void check(const System& system)
{
  const std::size_t atoms = system.orbital_count.size();
  if (atoms == 0 || system.abf_count.size() != atoms || system.c_neighbours.size() != atoms ||
      system.v_neighbours.size() != atoms || system.c_offset.size() != atoms || system.t.size() != atoms ||
      system.v.size() != atoms)
    throw std::invalid_argument("the arrays of a system do not agree in the number of atoms");
  const auto valid = [atoms](const Site& site) {
    return site.atom >= 0 && static_cast<std::size_t>(site.atom) < atoms;
  };
  for (std::size_t a = 0; a < atoms; ++a) {
    const std::vector<Site>& c = system.c_neighbours[a];
    const std::vector<Site>& v = system.v_neighbours[a];
    const Site self{static_cast<int>(a),{0,0,0}};
    if (c.empty() || v.empty() || !(c.front() == self) || !(v.front() == self))
      throw std::invalid_argument("the neighbour lists of an atom must begin with the atom itself");
    const std::vector<std::size_t>& offset = system.c_offset[a];
    if (offset.size() != c.size()+1 || offset.front() != 0)
      throw std::invalid_argument("the column offsets of the T blocks do not match the C neighbours");
    for (std::size_t i = 0; i < c.size(); ++i)
      if (!valid(c[i]) || offset[i+1] < offset[i] ||
          offset[i+1]-offset[i] != system.orbital_count[static_cast<std::size_t>(c[i].atom)])
        throw std::invalid_argument("a T block does not match the orbitals of its C neighbour");
    if (system.t[a].size() != system.abf_count[a]*system.orbital_count[a]*offset.back())
      throw std::invalid_argument("the T blocks of an atom have the wrong size");
    if (system.v[a].size() != v.size()) throw std::invalid_argument("the V blocks do not match the V neighbours");
    for (std::size_t i = 0; i < v.size(); ++i)
      if (!valid(v[i]) || system.v[a][i].size() != system.abf_count[a]*system.abf_count[static_cast<std::size_t>(v[i].atom)])
        throw std::invalid_argument("a V block does not match the ABFs of its V neighbour");
  }
}

std::vector<std::size_t> orbital_offsets(const System& system)
{
  std::vector<std::size_t> offset(1,0);
  for (const std::size_t u : system.orbital_count) offset.push_back(offset.back()+u);
  return offset;
}

// For every column l of the T blocks of atom b: the orbital of the unit cell
// that the column belongs to.  Lattice images of an atom give the same
// orbitals.
std::vector<std::size_t> folded_columns(const System& system, const std::vector<std::size_t>& offset, std::size_t b)
{
  std::vector<std::size_t> folded;
  folded.reserve(system.c_offset[b].back());
  for (const Site& site : system.c_neighbours[b]) {
    const std::size_t c = static_cast<std::size_t>(site.atom);
    for (std::size_t lambda = 0; lambda < system.orbital_count[c]; ++lambda) folded.push_back(offset[c]+lambda);
  }
  return folded;
}

// The transpose of the rows x columns array of block, written over it.
void transpose_in_place(double* block, std::size_t rows, std::size_t columns, std::vector<double>& scratch)
{
  scratch.assign(block,block+rows*columns);
  for (std::size_t c = 0; c < columns; ++c)
    for (std::size_t r = 0; r < rows; ++r) block[c*rows+r] = scratch[r*columns+c];
}

// The columns of D[loc(A), .] of the columns l of the T blocks of a group:
// column[l], and negative[l] != 0 where D[., l] is minus that column, for a
// site of a class of folded columns (fold_columns()).  negative is empty
// when no column is negative.  The first u_b columns belong to B itself and
// have one sign.
struct GroupColumns {
  std::vector<std::size_t> column;
  std::vector<char> negative;
};

// A run of neighbouring columns in a list of columns: the entries first to
// first+count-1 of the list are the columns column to column+count-1, all
// with the same sign.
struct Run {
  std::size_t first, column, count;
  bool negative;
};

void find_runs(const GroupColumns& columns, std::vector<Run>& runs)
{
  const std::vector<std::size_t>& column = columns.column;
  const auto negative = [&columns](std::size_t l) { return !columns.negative.empty() && columns.negative[l] != 0; };
  runs.clear();
  for (std::size_t l = 0; l < column.size();) {
    std::size_t count = 1;
    while (l+count < column.size() && column[l+count] == column[l]+count && negative(l+count) == negative(l)) ++count;
    runs.push_back(Run{l,column[l],count,negative(l)});
    l += count;
  }
}

// G_P[loc(B), .] as [l, mu] from G_P [column, mu], ua values per column,
// with the signs of the runs.  Its first u_b rows are G_P[B, .].
void gather_runs(const std::vector<Run>& runs, const double* gp, std::size_t ua, double* gathered)
{
  for (const Run& run : runs) {
    const double* source = gp+run.column*ua;
    double* target = gathered+run.first*ua;
    if (!run.negative) {
      std::copy_n(source,run.count*ua,target);
    } else {
      for (std::size_t e = 0; e < run.count*ua; ++e) target[e] = -source[e];
    }
  }
}

// bracket_P[loc(B), .] += X4 [l, mu] with the signs of the runs.  Two runs
// may add to one column: their additions follow the order of l.
void scatter_runs(const std::vector<Run>& runs, const double* x4, std::size_t ua, double* bp,
                  const DenseBackend& backend)
{
  for (const Run& run : runs) {
    double* target = bp+run.column*ua;
    const double* source = x4+run.first*ua;
    backend.add_row(target,source,run.count*ua,run.negative ? -1.0 : 1.0);
  }
}

// bracket_P[B, .] += X3 [nu, mu] at the columns of B, with their sign.
void scatter_centre(const GroupColumns& columns, std::size_t ub, const double* x3, std::size_t ua, double* bp,
                    const DenseBackend& backend)
{
  if (ub == 0) return;
  const bool negative = !columns.negative.empty() && columns.negative[0] != 0;
  // All orbitals of B itself occupy one contiguous run with the same sign.
  backend.add_row(bp+columns.column[0]*ua,x3,ub*ua,negative ? -1.0 : 1.0);
}

// D[A, loc(B)] as [mu, l] and D[A, B] as [nu, mu] from the first u_a rows of
// D[loc(A), .], s columns wide, with the signs of the columns.
void density_columns(const double* da, std::size_t s, std::size_t ua, std::size_t ub, std::size_t lb,
                     const std::vector<Run>& runs,
                     std::vector<double>& dl, std::vector<double>& dba)
{
  dl.resize(ua*lb);
  for (std::size_t mu = 0; mu < ua; ++mu)
    for (const Run& run : runs) {
      const double* source = da+mu*s+run.column;
      double* target = dl.data()+mu*lb+run.first;
      if (!run.negative) std::copy_n(source,run.count,target);
      else for (std::size_t i = 0; i < run.count; ++i) target[i] = -source[i];
    }
  // B itself is the first ub columns of the gathered matrix.
  dba.resize(ub*ua);
  for (std::size_t nu = 0; nu < ub; ++nu)
    for (std::size_t mu = 0; mu < ua; ++mu) dba[nu*ua+mu] = dl[mu*lb+nu];
}

// The arrays of one piece of the ABFs of a centre atom: the pieces of
// centre_contribution() can run at the same time.
struct PieceWork {
  std::vector<double> scratch, gathered, x3, x4, k1, second;
};

template <class AtomAt>
std::size_t v_batch_count(std::size_t first, std::size_t groups, std::size_t rows, std::size_t width, AtomAt atom)
{
  constexpr std::size_t panel_elements = 16*1024*1024/sizeof(double);
  constexpr std::size_t panel_rows = 64;
  const std::size_t elements = rows*width;
  if (elements == 0) return 1;
  const std::size_t limit = std::min(panel_elements/elements,(panel_rows+rows-1)/rows);
  const std::size_t b = atom(first);
  std::size_t count = 1;
  while (count < limit && count < groups-first && atom(first+count) == b) ++count;
  return count;
}

// Consecutive V images of the same atom multiply the same T table. Stack
// their V rows for BLAS so a narrow product can reuse T across more rows.
// The panel is consumed in neighbour order, including the half-weighted V0.
class HostVProducts {
 public:
  template <class Sink>
  const double* group(std::size_t g, std::size_t p_first, std::size_t np, std::size_t nq, std::size_t width,
                       Sink& sink, const DenseBackend& backend)
  {
    const std::size_t elements = np*width;
    if (g >= end_) {
      const std::size_t b = sink.atom(g);
      const std::size_t count = backend.built_in() ? 1 : v_batch_count(g,sink.groups(),np,width,
        [&sink](std::size_t index) { return sink.atom(index); });
      const double* v = sink.v(g)+p_first*nq;
      if (count > 1) {
        packed_.resize(count*np*nq);
        for (std::size_t i = 0; i < count; ++i)
          std::copy_n(sink.v(g+i)+p_first*nq,np*nq,packed_.data()+i*np*nq);
        v = packed_.data();
      }
      const std::size_t needed = std::max<std::size_t>(1,count*elements);
      if (capacity_ < needed) {
        w_ = std::make_unique_for_overwrite<double[]>(needed);
        capacity_ = needed;
      }
      backend.multiply(count*np,width,nq,1.0,v,sink.t(b),0.0,w_.get());
      first_ = g;
      end_ = g+count;
    }
    return w_.get()+(g-first_)*elements;
  }

 private:
  std::vector<double> packed_;
  std::unique_ptr<double[]> w_;
  std::size_t first_ = 0, end_ = 0, capacity_ = 0;
};

// The number of pieces of the work of `count` ABFs of a centre atom: the
// threads of the backend, or the ABFs when they are fewer.  Every loop of the
// build of these ABFs is asked for one call for each piece.
std::size_t piece_count(std::size_t count, const DenseBackend& backend)
{
  return std::max<std::size_t>(1,std::min(backend.pieces(),count));
}

// The first ABF of every atom in the count over the ABFs of all atoms, and
// their number at the end.
std::vector<std::size_t> abf_offsets(const System& system)
{
  std::vector<std::size_t> offset(1,0);
  for (const std::size_t n : system.abf_count) offset.push_back(offset.back()+n);
  return offset;
}

// The ABFs first <= P < last of one centre atom, counted within the atom.
struct CentrePart {
  std::size_t atom, first, last;
};

// The parts of the centre atoms that the ABFs first <= P < last hold, P in
// the count over all atoms (abf_offsets()), in the order of the atoms.
std::vector<CentrePart> centre_parts(const std::vector<std::size_t>& offset, std::size_t first, std::size_t last)
{
  std::vector<CentrePart> parts;
  for (std::size_t a = 0; a+1 < offset.size(); ++a) {
    const std::size_t from = std::max(first,offset[a]), to = std::min(last,offset[a+1]);
    if (from < to) parts.push_back(CentrePart{a,from-offset[a],to-offset[a]});
  }
  return parts;
}

// The contribution of the centre atom a, section 6.4.  The columns of the
// density matrix are numbered 0..s-1 by the caller: the orbitals of the sites
// of S in the site form, the orbitals of the unit cell in the Gamma form.
// dloc is D[loc(A), columns], width(a) x s; its first u_a rows belong to A.
//
// The contribution is a sum over the ABFs P of the centre: G, W, the four
// terms and the last product are separate for every P.  The call computes
// the part of the ABFs p_first <= P < p_last, and the parts of an atom add up
// to its contribution (section 6.7).  Below, np is the number of ABFs of the
// part, and P counts them from 0.
//
// The sink hands out the blocks and receives the results.  Its groups are
// the V neighbours of the centre: one site each in the site form, all images
// of one atom together in the Gamma form.
//   groups()        the number of groups
//   atom(g)         the atom b of group g
//   v(g)            its V block [P, Q]
//   t(x), width(x)  the T blocks of atom x, [(P,mu), l] with width(x) columns
//   columns(g)      the column of the density matrix of every column l of
//                   t(atom(g)) and its sign (GroupColumns); the first u_b
//                   of them belong to B itself
//   first(g, t1, backend)    rows A, columns B        term (i)
//   second(g, t2, backend)   rows A, columns loc(B)   term (ii)
//   last(t4, backend, pieces)
//                   rows loc(A), all columns      terms (iii) and (iv)
// Term (iii) is added to the bracket of term (iv) at the columns of B, so one
// product with the T blocks transforms both.  A sink may add the last result
// in a loop of the backend with one call for each piece.
//
// Layouts, with P and mu on A, Q and nu on B, l a column of loc(B):
//   T_a [(P,mu), lambda]   W [(P,nu), l]   G and the bracket [(P,column), mu]
// The two products with the T blocks of the centre give and take G and the
// bracket as [(P,mu), column]; the arrays are turned in between.  The part of
// one P is then one piece of memory, and the entries of one column lie
// together in it.
//
// The four terms of a V neighbour are computed for one P at a time.  W_P is a
// matrix [nu, l] that a product takes as it is or transposed.  One product
// over all P needs a second copy of W with l before nu and the columns of
// loc(B) of all of G in a new order; that form took 1.5 to 1.8 times as long
// (section 12 of the implementation guide).
//
// The work of the single P runs in pieces: the loop of the backend may give
// every piece to another thread.  Piece c holds the ABFs c np/pieces to
// (c+1) np/pieces - 1, with integer divisions.  The parts of G and of the
// bracket of different P are different memory.  Terms (i) and (ii) are sums
// over P: every piece adds up its own P in arrays of its own, and the sums of
// the pieces are added in the order of the pieces.  With one piece the
// operations and their order are those of a loop over all P.  The number of
// pieces is piece_count(); the callers that gather dloc in pieces use the
// same number.
template <class Sink>
void centre_contribution(const System& system, std::size_t a, std::size_t p_first, std::size_t p_last, std::size_t s,
                         const double* dloc, Sink& sink, const DenseBackend& backend)
{
  const std::size_t np = p_last-p_first, ua = system.orbital_count[a], ell = sink.width(a);
  const std::size_t rows = np*ua, part = s*ua;
  const double* tst = sink.t(a)+p_first*ua*ell;                        // the rows of the ABFs of the part
  const double* da = dloc;

  const std::size_t pieces = piece_count(np,backend);
  const auto begin = [np,pieces](std::size_t c) { return c*np/pieces; };
  std::vector<PieceWork> work(pieces);

  // The products write every element of G and of the last result: the two
  // arrays are not set to zero first.  The bracket is set to zero by the
  // pieces that fill it.
  const std::unique_ptr<double[]> g(new double[rows*s]), bracket(new double[rows*s]);
  backend.multiply(rows,s,ell,1.0,tst,dloc,0.0,g.get());               // G = T D[loc(A), .]
  backend.parallel_for(pieces,[&](std::size_t c) {
    for (std::size_t p = begin(c); p < begin(c+1); ++p) {
      transpose_in_place(g.get()+p*part,ua,s,work[c].scratch);
      std::fill_n(bracket.get()+p*part,part,0.0);
    }
  });

  std::vector<Run> runs;
  HostVProducts v_products;
  std::vector<double> dl, dba, first;
  for (std::size_t ib = 0; ib < sink.groups(); ++ib) {
    const std::size_t b = sink.atom(ib);
    const std::size_t nq = system.abf_count[b], ub = system.orbital_count[b], lb = sink.width(b);
    const GroupColumns& columns = sink.columns(ib);                    // lb entries
    find_runs(columns,runs);

    // W_{P,B} = sum_Q V_PQ T_Q, equation (10), for the rows P of the part
    const double* w = v_products.group(ib,p_first,np,nq,ub*lb,sink,backend);

    // D[A, loc(B)] as [mu, l] and D[A, B] as [nu, mu]
    density_columns(da,s,ua,ub,lb,runs,dl,dba);

    backend.parallel_for(pieces,[&](std::size_t c) {
      PieceWork& mine = work[c];
      mine.gathered.resize(lb*ua);
      mine.x3.resize(ub*ua);
      mine.x4.resize(lb*ua);
      mine.k1.assign(ub*ua,0.0);                                         // term (i) as [nu, mu]
      mine.second.assign(ua*lb,0.0);
      for (std::size_t p = begin(c); p < begin(c+1); ++p) {
        const double* wp = w+p*ub*lb;                                    // W_P [nu, l]
        const double* gp = g.get()+p*part;                               // G_P [column, mu]
        double* bp = bracket.get()+p*part;                               // bracket_P [column, mu]

        // G_P[loc(B), .] as [l, mu]; its first u_b rows are G_P[B, .]
        gather_runs(runs,gp,ua,mine.gathered.data());

        // (i)  sum_l W_P[., l] G_P[loc(B), .]
        backend.multiply(ub,ua,lb,1.0,wp,mine.gathered.data(),1.0,mine.k1.data());

        // (ii)  sum_nu G_P[B, .]^T W_P
        backend.transposed_multiply(ua,lb,ub,1.0,mine.gathered.data(),wp,1.0,mine.second.data());

        // (iii)  bracket_P[B, .] += W_P D[A, loc(B)]^T
        backend.multiply_transposed(ub,ua,lb,1.0,wp,dl.data(),0.0,mine.x3.data());
        scatter_centre(columns,ub,mine.x3.data(),ua,bp,backend);

        // (iv)  bracket_P[loc(B), .] += W_P^T D[A, B]^T
        backend.transposed_multiply(lb,ua,ub,1.0,wp,dba.data(),0.0,mine.x4.data());
        scatter_runs(runs,mine.x4.data(),ua,bp,backend);
      }
    });

    // The sums of the pieces, added to those of the first piece in the order
    // of the pieces.  The second array is long: its elements are divided
    // among the calls of a loop, and every element is added up by one call.
    std::vector<double>& k1 = work[0].k1;
    std::vector<double>& second = work[0].second;
    for (std::size_t c = 1; c < pieces; ++c) backend.add_row(k1.data(),work[c].k1.data(),ub*ua,1.0);
    if (pieces > 1)
      backend.parallel_for(pieces,[&](std::size_t share) {
        const std::size_t from = share*(ua*lb)/pieces, to = (share+1)*(ua*lb)/pieces;
        for (std::size_t c = 1; c < pieces; ++c)
          backend.add_row(second.data()+from,work[c].second.data()+from,to-from,1.0);
      });

    first.resize(ua*ub);
    for (std::size_t mu = 0; mu < ua; ++mu)
      for (std::size_t nu = 0; nu < ub; ++nu) first[mu*ub+nu] = k1[nu*ua+mu];
    sink.first(ib,first.data(),backend);
    sink.second(ib,second.data(),backend);
  }

  // rows loc(A):  sum_P T_P^T bracket_P
  backend.parallel_for(pieces,[&](std::size_t c) {
    for (std::size_t p = begin(c); p < begin(c+1); ++p)
      transpose_in_place(bracket.get()+p*part,s,ua,work[c].scratch);
  });
  const std::unique_ptr<double[]> last(new double[ell*s]);
  backend.transposed_multiply(ell,s,rows,1.0,tst,bracket.get(),0.0,last.get());
  sink.last(last.get(),backend,pieces);
}

// The derivatives of E_x = (1/2) sum D K with respect to the blocks of the
// centre atom a, for K = factor times the sum of the contributions of all
// centres and a symmetric density matrix: equations (16) and (17) with the
// arrays of centre_contribution().  The sink is used for its blocks and
// columns only.
//
// The contribution of the centre to E_x is factor times the sum over P, mu
// and the columns of G_P times the bracket of terms (iii) and (iv).
//   dt [(P,mu), lambda] = 2 factor sum_column bracket_P[column, mu] D[loc(A)_lambda, column]
// The T blocks of the centre enter this sum through G and the sums of other
// centres through W; the two parts are equal, hence the factor 2.
//   dv[g] [P, Q] = factor sum_{nu l} T_Q[nu, l] H_P[nu, l],
//   H_P = D[B, A] G_P[., loc(B)] + G_P[B, .] D[A, loc(B)]
// The V block of group g enters the sum of this centre only.
//
// Both derivatives are separate for every ABF P of the centre, and the call
// computes those of the ABFs p_first <= P < p_last: dt and dv[g] get the
// rows of these ABFs, np = p_last - p_first of them, and nothing else.
//
// The work of the single P runs in pieces, as in centre_contribution(): the
// loop of the backend may give every piece to another thread.  Nothing in
// that work is a sum over P, so the result is the same for every number of
// pieces, bit for bit.
//
// With through, the half form (section 6.7 of the implementation guide).
// The sink is that of the half build: its groups are the V neighbours that
// the half build goes through, the centre itself with half its V block, and
// E_x = 2 factor sum_g sum_P W_P o H_P.  Then
//   dt     is the expression above, the part through G of this centre;
//   dv[g]  = 2 factor s_g sum_{nu l} T_Q[nu, l] H_P[nu, l], with s_g = 1/2
//          for the halved V block of the centre and 1 for the others: the
//          derivative with respect to the stored V block;
//   (*through)[b] [(Q,nu), l] += 2 factor sum_P V_g[P, Q] H_P[nu, l], with
//          the V block V_g of the group as the sink has it: the part of the
//          T blocks of atom b = atom(g) that goes through W, in the layout
//          of sink.t(b).  The array of an atom is made when the first group
//          of the atom reaches it.
// These products run over all P of the call on the calling thread, so the
// result is still the same for every number of pieces.
template <class Sink>
void centre_derivatives(const System& system, std::size_t a, std::size_t p_first, std::size_t p_last, std::size_t s,
                        const double* dloc, Sink& sink, double factor, const DenseBackend& backend,
                        std::vector<double>& dt, std::vector<std::vector<double>>& dv,
                        std::vector<std::vector<double>>* through = nullptr)
{
  const std::size_t np = p_last-p_first, ua = system.orbital_count[a], ell = sink.width(a);
  const std::size_t rows = np*ua, part = s*ua;
  const double* tst = sink.t(a)+p_first*ua*ell;
  const double* da = dloc;

  const std::size_t pieces = piece_count(np,backend);
  const auto begin = [np,pieces](std::size_t c) { return c*np/pieces; };
  std::vector<PieceWork> work(pieces);

  const std::unique_ptr<double[]> g(new double[rows*s]), bracket(new double[rows*s]);
  backend.multiply(rows,s,ell,1.0,tst,dloc,0.0,g.get());               // G = T D[loc(A), .]
  backend.parallel_for(pieces,[&](std::size_t c) {
    for (std::size_t p = begin(c); p < begin(c+1); ++p) {
      transpose_in_place(g.get()+p*part,ua,s,work[c].scratch);
      std::fill_n(bracket.get()+p*part,part,0.0);
    }
  });

  std::vector<Run> runs;
  HostVProducts v_products;
  std::vector<double> dl, dba, h;
  dv.resize(sink.groups());
  for (std::size_t ib = 0; ib < sink.groups(); ++ib) {
    const std::size_t b = sink.atom(ib);
    const std::size_t nq = system.abf_count[b], ub = system.orbital_count[b], lb = sink.width(b);
    const GroupColumns& columns = sink.columns(ib);                    // lb entries
    find_runs(columns,runs);

    const double* w = v_products.group(ib,p_first,np,nq,ub*lb,sink,backend);

    density_columns(da,s,ua,ub,lb,runs,dl,dba);                        // D[A, loc(B)] and D[A, B]

    h.resize(np*ub*lb);
    backend.parallel_for(pieces,[&](std::size_t c) {
      PieceWork& mine = work[c];
      mine.gathered.resize(lb*ua);
      mine.x3.resize(ub*ua);
      mine.x4.resize(lb*ua);
      for (std::size_t p = begin(c); p < begin(c+1); ++p) {
        const double* wp = w+p*ub*lb;                                  // W_P [nu, l]
        const double* gp = g.get()+p*part;                             // G_P [column, mu]
        double* bp = bracket.get()+p*part;                             // bracket_P [column, mu]
        double* hp = h.data()+p*ub*lb;                                 // H_P [nu, l]

        // G_P[loc(B), .] as [l, mu]; its first u_b rows are G_P[B, .]
        gather_runs(runs,gp,ua,mine.gathered.data());

        // (iii)  bracket_P[B, .] += W_P D[A, loc(B)]^T
        backend.multiply_transposed(ub,ua,lb,1.0,wp,dl.data(),0.0,mine.x3.data());
        scatter_centre(columns,ub,mine.x3.data(),ua,bp,backend);

        // (iv)  bracket_P[loc(B), .] += W_P^T D[A, B]^T
        backend.transposed_multiply(lb,ua,ub,1.0,wp,dba.data(),0.0,mine.x4.data());
        scatter_runs(runs,mine.x4.data(),ua,bp,backend);

        // H_P = D[B, A] G_P[., loc(B)] + G_P[B, .] D[A, loc(B)]
        backend.multiply_transposed(ub,lb,ua,1.0,dba.data(),mine.gathered.data(),0.0,hp);
        backend.multiply(ub,lb,ua,1.0,mine.gathered.data(),dl.data(),1.0,hp);
      }
    });
    dv[ib].resize(np*nq);
    const double weight = through == nullptr ? factor : 2.0*factor*sink.v_scale(ib);
    backend.multiply_transposed(np,nq,ub*lb,weight,h.data(),sink.t(b),0.0,dv[ib].data());
    if (through != nullptr) {
      std::vector<double>& target = (*through)[b];
      const bool fresh = target.empty();
      if (fresh) target.resize(nq*ub*lb);
      backend.transposed_multiply(nq,ub*lb,np,2.0*factor,sink.v(ib)+p_first*nq,h.data(),fresh ? 0.0 : 1.0,
                                  target.data());
    }
  }

  backend.parallel_for(pieces,[&](std::size_t c) {
    for (std::size_t p = begin(c); p < begin(c+1); ++p)
      transpose_in_place(bracket.get()+p*part,s,ua,work[c].scratch);
  });
  dt.resize(rows*ell);
  backend.multiply_transposed(rows,ell,s,2.0*factor,bracket.get(),dloc,0.0,dt.data());
}

// ---- site form -------------------------------------------------------------

std::array<int,3> sum(const std::array<int,3>& a, const std::array<int,3>& b)
{
  return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};
}

std::array<int,3> difference(const std::array<int,3>& a, const std::array<int,3>& b)
{
  return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};
}

std::array<int,4> site_key(const Site& site)
{
  return {site.atom,site.cell[0],site.cell[1],site.cell[2]};
}

// The half build (section 6.4 of the guide).  The contribution of the centre
// a through its V neighbour B = (b, R) is the transpose of the contribution
// of the centre b through its V neighbour (a, -R): the V blocks of the two
// pairs are each other's transposes, and the density matrix is symmetric.
// The half build of the site form takes one pair of the two: R > 0 in the
// order of the components, or R = 0 and b > a.  The centre itself, b = a at
// R = 0, is its own mirror image and enters with half its V block.  In the
// Gamma form the images of an atom b are one group, and the group of b for
// the centre a is the transpose of the group of a for the centre b: the half
// build takes the groups b > a and half the group of the centre itself
// (GammaSink).  The sum X over all centres gives K = X + X^T in both forms.
bool half_pair(std::size_t a, const Site& b)
{
  for (const int c : b.cell)
    if (c != 0) return c > 0;
  return static_cast<std::size_t>(b.atom) > a;
}

// The V neighbours of the centre a that a build goes through: all of them,
// or those of the half build.  The centre itself comes first in both.
std::vector<std::size_t> group_neighbours(const System& system, std::size_t a, bool half,
                                          const BlockLayout* layout = nullptr)
{
  const std::vector<Site>& v = system.v_neighbours[a];
  const auto keep = [&](std::size_t i) { return !half || i == 0 || half_pair(a,v[i]); };
  std::vector<std::size_t> list;
  if (layout != nullptr && !layout->active_v_neighbours.empty()) {
    for (const std::size_t i : layout->active_v_neighbours[a])
      if (keep(i)) list.push_back(i);
    return list;
  }
  for (std::size_t i = 0; i < v.size(); ++i)
    if (keep(i)) list.push_back(i);
  return list;
}

// S(A) of the centre atom a for the V neighbours B of the list: the sites of
// loc(B), in the order of their first appearance.
std::vector<Site> column_sites(const System& system, std::size_t a, const std::vector<std::size_t>& neighbours)
{
  std::vector<Site> sites;
  std::set<std::array<int,4>> seen;
  for (const std::size_t i : neighbours) {
    const Site& b = system.v_neighbours[a][i];
    for (const Site& c : system.c_neighbours[static_cast<std::size_t>(b.atom)]) {
      const Site site{c.atom,sum(b.cell,c.cell)};
      if (seen.insert(site_key(site)).second) sites.push_back(site);
    }
  }
  return sites;
}

// S(A) for all V neighbours.
std::vector<Site> column_sites(const System& system, std::size_t a)
{
  return column_sites(system,a,group_neighbours(system,a,false));
}

// The column of D[loc(A), S] that a site of S(A) reads: the site of S that
// stands for its class, and whether the column is minus that of the site.
struct ColumnSite {
  std::size_t site;
  bool negative;
};

// S and the column of every site of S(A).  S is S(A) itself; with the
// columns of the system folded (fold_columns()) it has one site of every
// class of sites whose cells agree modulo the period, the first of the class
// in the order of S(A).  A site at the cell of that site plus nT reads its
// column times s_T, -1 to the power of the sum of T_i over the antiperiodic
// directions.
struct FoldedSites {
  std::vector<Site> sites;
  std::map<std::array<int,4>,ColumnSite> index;
};

FoldedSites folded_sites(const System& system, std::vector<Site> sites)
{
  FoldedSites folded;
  const VFolding& folding = system.folding;
  if (!folding.columns) {
    for (std::size_t j = 0; j < sites.size(); ++j) folded.index.emplace(site_key(sites[j]),ColumnSite{j,false});
    folded.sites = std::move(sites);
    return folded;
  }
  const std::array<int,3>& n = folding.period;
  std::map<std::array<int,4>,std::size_t> classes;
  for (const Site& site : sites) {
    std::array<int,4> key{site.atom,0,0,0};
    for (std::size_t i = 0; i < 3; ++i) key[i+1] = (site.cell[i]%n[i]+n[i])%n[i];
    const auto [found, fresh] = classes.emplace(key,folded.sites.size());
    if (fresh) folded.sites.push_back(site);
    const Site& first = folded.sites[found->second];
    int turns = 0;                                    // the sum of T_i over the antiperiodic directions
    for (std::size_t i = 0; i < 3; ++i)
      if (folding.antiperiodic[i]) turns += (site.cell[i]-first.cell[i])/n[i];
    folded.index.emplace(site_key(site),ColumnSite{found->second,turns%2 != 0});
  }
  return folded;
}

class LayoutBlocks;

// Blocks is the store of the blocks of K: at(key) gives the block of a key,
// u_row x u_column elements.  With the store of an array in a layout
// (LayoutBlocks) the sink also gathers D and adds the last result in pieces.
// The sink of the half build (half) goes through the V neighbours of
// half_pair() and the centre itself, and S(A) has the sites of these only.
// The columns of D[loc(A), .] are those of the sites of S (folded_sites()):
// S(A), or one site of every class with the columns of the system folded.
template <class Blocks>
class SiteSink {
 public:
  SiteSink(const System& system, std::size_t a, double factor, Blocks& k, bool half = false)
      : system_(system), a_(a), factor_(factor), k_(k), half_(half), offset_(1,0)
  {
    if constexpr (std::is_same_v<Blocks,LayoutBlocks>) neighbours_ = group_neighbours(system,a,half,&k_.layout());
    else neighbours_ = group_neighbours(system,a,half);
    FoldedSites folded = folded_sites(system,column_sites(system,a,neighbours_));
    sites_ = std::move(folded.sites);
    index_ = std::move(folded.index);
    for (const Site& site : sites_)
      offset_.push_back(offset_.back()+system.orbital_count[static_cast<std::size_t>(site.atom)]);
    if (half) {
      const std::vector<double>& block = system.v[a][0];
      onsite_.resize(block.size());
      for (std::size_t e = 0; e < block.size(); ++e) onsite_[e] = 0.5*block[e];
    }
  }

  std::size_t size() const noexcept { return offset_.back(); }

  // Every V neighbour of the build is a group of its own, with the blocks as
  // they are stored; the centre itself has half its V block in the half
  // build.
  std::size_t groups() const noexcept { return neighbours_.size(); }
  std::size_t atom(std::size_t g) const { return static_cast<std::size_t>(neighbour(g).atom); }
  const double* v(std::size_t g) const
  {
    return half_ && neighbours_[g] == 0 ? onsite_.data() : system_.v[a_][neighbours_[g]].data();
  }
  // The ratio of v(g) to the stored V block, and the index of the V
  // neighbour of group g among those of the centre.
  double v_scale(std::size_t g) const { return half_ && neighbours_[g] == 0 ? 0.5 : 1.0; }
  std::size_t neighbour_index(std::size_t g) const { return neighbours_[g]; }
  const double* t(std::size_t atom) const { return system_.t[atom].data(); }
  std::size_t width(std::size_t atom) const { return system_.c_offset[atom].back(); }

  // D[loc(A), S]
  std::vector<double> density(const DensityBlocks& blocks) const
  {
    const std::vector<Site>& loc = system_.c_neighbours[a_];
    const std::size_t s = size();
    std::vector<double> dloc(system_.c_offset[a_].back()*s), block;
    for (std::size_t i = 0; i < loc.size(); ++i) {
      const std::size_t rows = system_.orbital_count[static_cast<std::size_t>(loc[i].atom)];
      for (std::size_t j = 0; j < sites_.size(); ++j) {
        const std::size_t columns = offset_[j+1]-offset_[j];
        block.assign(rows*columns,0.0);
        blocks(BlockKey{loc[i].atom,sites_[j].atom,difference(sites_[j].cell,loc[i].cell)},block);
        for (std::size_t r = 0; r < rows; ++r)
          std::copy_n(block.begin()+static_cast<std::ptrdiff_t>(r*columns),columns,
                      dloc.begin()+static_cast<std::ptrdiff_t>((system_.c_offset[a_][i]+r)*s+offset_[j]));
      }
    }
    return dloc;
  }

  // D[loc(A), S] from an array of D in the layout of the store of K.  The
  // sites of loc(A) are divided into pieces, and the pieces copy the rows of
  // their sites; a loop of the backend may run them at the same time.  The
  // blocks of the pairs of sites cover the array, so every element is
  // written.  The index of the block of every pair is kept for last().
  std::unique_ptr<double[]> density(std::span<const double> values, const DenseBackend& backend, std::size_t pieces)
  {
    static_assert(std::is_same_v<Blocks,LayoutBlocks>,"only a store in a layout gathers D in pieces");
    const BlockLayout& layout = k_.layout();
    const std::vector<Site>& loc = system_.c_neighbours[a_];
    const std::vector<std::size_t>& first = system_.c_offset[a_];      // the first row of every site of loc(A)
    const std::size_t s = size(), count = sites_.size();
    std::unique_ptr<double[]> dloc(new double[first.back()*s]);
    block_.resize(loc.size()*count);
    backend.parallel_for(pieces,[&](std::size_t c) {
      for (std::size_t i = c*loc.size()/pieces; i < (c+1)*loc.size()/pieces; ++i) {
        const std::size_t rows = first[i+1]-first[i];
        for (std::size_t j = 0; j < count; ++j) {
          const std::size_t b = k_.find(BlockKey{loc[i].atom,sites_[j].atom,difference(sites_[j].cell,loc[i].cell)});
          block_[i*count+j] = b;
          const std::size_t columns = offset_[j+1]-offset_[j];
          double* target = dloc.get()+first[i]*s+offset_[j];
          if (b == layout.keys.size()) {
            for (std::size_t r = 0; r < rows; ++r) std::fill_n(target+r*s,columns,0.0);
          } else {
            const double* source = values.data()+layout.offset[b];
            for (std::size_t r = 0; r < rows; ++r) std::copy_n(source+r*columns,columns,target+r*s);
          }
        }
      }
    });
    return dloc;
  }

  // For the device (section 11): every row of every pair of a site i of
  // loc(A) and a site j of S, in the order of density(), with its offset in
  // D[loc(A), S] (local), the offset of the same row of the block in the
  // layout (stored) and its length.  The rows of site i begin at begin[i].
  // Two rows of one site of loc(A) never lie in the same block of the
  // layout, so the rows of one site can be added to K at the same time.
  bool device_rows(std::vector<long long>& local, std::vector<long long>& stored, std::vector<int>& length,
                   std::vector<std::size_t>& begin) const
  {
    static_assert(std::is_same_v<Blocks,LayoutBlocks>,"only a store in a layout gives the rows for the device");
    const BlockLayout& layout = k_.layout();
    const std::vector<Site>& loc = system_.c_neighbours[a_];
    const std::vector<std::size_t>& first = system_.c_offset[a_];
    const std::size_t s = size();
    bool missing = false;
    begin.assign(1,local.size());
    for (std::size_t i = 0; i < loc.size(); ++i) {
      for (std::size_t j = 0; j < sites_.size(); ++j) {
        const std::size_t b = k_.find(BlockKey{loc[i].atom,sites_[j].atom,difference(sites_[j].cell,loc[i].cell)});
        if (b == layout.keys.size()) {
          missing = true;
          continue;
        }
        const std::size_t columns = offset_[j+1]-offset_[j];
        for (std::size_t r = first[i]; r < first[i+1]; ++r) {
          local.push_back(static_cast<long long>(r*s+offset_[j]));
          stored.push_back(static_cast<long long>(layout.offset[b]+(r-first[i])*columns));
          length.push_back(static_cast<int>(columns));
        }
      }
      begin.push_back(local.size());
    }
    return missing;
  }

  // The offset in the layout of the block of K of term (i) of group ib.
  long long device_first(std::size_t ib) const
  {
    const Site& b = neighbour(ib);
    return block_offset(BlockKey{static_cast<int>(a_),b.atom,b.cell});
  }

  // The rows of term (ii) of group ib: for every site of loc(B) and every
  // orbital mu of A the offset of the row in the layout (stored), the offset
  // in the array of the term, u_a x l_B (local), and the length.  The sites
  // of loc(B) are different blocks.
  void device_second(std::size_t ib, std::vector<long long>& stored, std::vector<long long>& local,
                     std::vector<int>& length) const
  {
    const Site& b = neighbour(ib);
    const std::size_t atom = static_cast<std::size_t>(b.atom);
    const std::size_t ua = system_.orbital_count[a_], lb = system_.c_offset[atom].back();
    const std::vector<Site>& loc = system_.c_neighbours[atom];
    for (std::size_t j = 0; j < loc.size(); ++j) {
      const std::size_t begin = system_.c_offset[atom][j], width = system_.c_offset[atom][j+1]-begin;
      const long long block = block_offset(BlockKey{static_cast<int>(a_),loc[j].atom,sum(b.cell,loc[j].cell)});
      if (block < 0) continue;
      for (std::size_t mu = 0; mu < ua; ++mu) {
        stored.push_back(block+static_cast<long long>(mu*width));
        local.push_back(static_cast<long long>(mu*lb+begin));
        length.push_back(static_cast<int>(width));
      }
    }
  }

  // The number of sites of S, and whether S has one site of every class of
  // folded columns.
  std::size_t site_count() const noexcept { return sites_.size(); }
  bool folds_columns() const noexcept { return system_.folding.columns; }

  const GroupColumns& columns(std::size_t ib)
  {
    const Site& b = neighbour(ib);
    columns_.column.clear();
    columns_.negative.clear();
    bool negative = false;
    for (const Site& c : system_.c_neighbours[static_cast<std::size_t>(b.atom)]) {
      const ColumnSite& site = index_.at(site_key(Site{c.atom,sum(b.cell,c.cell)}));
      for (std::size_t column = offset_[site.site]; column < offset_[site.site+1]; ++column) {
        columns_.column.push_back(column);
        columns_.negative.push_back(site.negative ? 1 : 0);
      }
      negative = negative || site.negative;
    }
    if (!negative) columns_.negative.clear();
    return columns_;
  }

  void first(std::size_t ib, const double* values, const DenseBackend& backend)
  {
    const Site& b = neighbour(ib);
    const std::span<double> block = k_.at(BlockKey{static_cast<int>(a_),b.atom,b.cell});
    if (!block.empty()) backend.add_row(block.data(),values,block.size(),factor_);
  }

  void second(std::size_t ib, const double* values, const DenseBackend& backend)
  {
    const Site& b = neighbour(ib);
    const std::size_t atom = static_cast<std::size_t>(b.atom);
    const std::size_t ua = system_.orbital_count[a_], lb = system_.c_offset[atom].back();
    const std::vector<Site>& loc = system_.c_neighbours[atom];
    for (std::size_t j = 0; j < loc.size(); ++j) {
      const std::size_t begin = system_.c_offset[atom][j], width = system_.c_offset[atom][j+1]-begin;
      const std::span<double> block = k_.at(BlockKey{static_cast<int>(a_),loc[j].atom,sum(b.cell,loc[j].cell)});
      if (!block.empty()) backend.add_rows(block.data(),width,values+begin,lb,ua,width,factor_);
    }
  }

  // K[loc(A), S] += factor values.  The store of a layout takes the blocks
  // that density() found, in pieces of the blocks: piece c adds to the
  // blocks whose index in the layout leaves the remainder c when divided by
  // the number of pieces.  Two pairs of sites share a block of K when loc(A)
  // holds two images of one atom.  Every piece goes through the pairs in the
  // order of the loop on one thread, so every element receives its additions
  // in the same order.  Another store, such as the map of a BlockMatrix,
  // takes the blocks on the calling thread.
  void last(const double* values, const DenseBackend& backend, std::size_t pieces)
  {
    const std::vector<Site>& loc = system_.c_neighbours[a_];
    const std::size_t s = size(), count = sites_.size();
    if constexpr (std::is_same_v<Blocks,LayoutBlocks>) {
      if (block_.size() != loc.size()*count)
        throw std::logic_error("the blocks of the exchange matrix are added before they are found");
      backend.parallel_for(pieces,[&](std::size_t piece) {
        for (std::size_t i = 0; i < loc.size(); ++i) {
          const std::size_t begin = system_.c_offset[a_][i], rows = system_.c_offset[a_][i+1]-begin;
          for (std::size_t j = 0; j < count; ++j) {
            const std::size_t b = block_[i*count+j];
            if (b == k_.layout().keys.size() || (pieces > 1 && b%pieces != piece)) continue;
            const std::size_t columns = offset_[j+1]-offset_[j];
            const std::span<double> block = k_.block(b);
            backend.add_rows(block.data(),columns,values+begin*s+offset_[j],s,rows,columns,factor_);
          }
        }
      });
    } else {
      (void)pieces;
      for (std::size_t i = 0; i < loc.size(); ++i) {
        const std::size_t begin = system_.c_offset[a_][i], rows = system_.c_offset[a_][i+1]-begin;
        for (std::size_t j = 0; j < count; ++j) {
          const std::size_t columns = offset_[j+1]-offset_[j];
          const std::span<double> block = k_.at(BlockKey{loc[i].atom,sites_[j].atom,difference(sites_[j].cell,loc[i].cell)});
          backend.add_rows(block.data(),columns,values+begin*s+offset_[j],s,rows,columns,factor_);
        }
      }
    }
  }

 private:
  long long block_offset(const BlockKey& key) const
  {
    static_assert(std::is_same_v<Blocks,LayoutBlocks>,"only a store in a layout gives offsets for the device");
    const BlockLayout& layout = k_.layout();
    const std::size_t i = k_.find(key);
    return i == layout.keys.size() ? -1 : static_cast<long long>(layout.offset[i]);
  }

  // The V neighbour of group g.
  const Site& neighbour(std::size_t g) const { return system_.v_neighbours[a_][neighbours_[g]]; }

  const System& system_;
  std::size_t a_;
  double factor_;
  Blocks& k_;
  bool half_;
  std::vector<std::size_t> neighbours_;             // the V neighbour of every group
  std::vector<double> onsite_;                      // half the V block of the centre itself (half build)
  std::vector<std::size_t> offset_;                 // first column of every site of S
  std::vector<Site> sites_;                         // S
  std::map<std::array<int,4>,ColumnSite> index_;    // the column of every site of S(A)
  GroupColumns columns_;
  std::vector<std::size_t> block_;                  // the block in the layout of every pair (i, j) of a site of
                                                    // loc(A) and a site of S, at i |S| + j; from density()
};

// ---- site form in one array --------------------------------------------------

// A layout must fit the system: the atoms of its keys exist, and every block
// has the size that the orbitals of its two atoms give.
void check(const System& system, const BlockLayout& layout)
{
  const std::size_t atoms = system.orbital_count.size(), blocks = layout.keys.size();
  if (layout.offset.size() != blocks+1 || layout.offset.front() != 0)
    throw std::invalid_argument("the offsets of a layout do not match its keys");
  for (std::size_t i = 0; i < blocks; ++i) {
    const BlockKey& key = layout.keys[i];
    if (key.row < 0 || key.column < 0 || static_cast<std::size_t>(key.row) >= atoms ||
        static_cast<std::size_t>(key.column) >= atoms)
      throw std::invalid_argument("an atom of a block of the layout does not exist");
    const std::size_t size = system.orbital_count[static_cast<std::size_t>(key.row)]*
                             system.orbital_count[static_cast<std::size_t>(key.column)];
    if (layout.offset[i+1] < layout.offset[i] || layout.offset[i+1]-layout.offset[i] != size)
      throw std::invalid_argument("a block of the layout does not match the orbitals of its atoms");
  }
}

// The blocks of an array in a layout.
class LayoutBlocks {
 public:
  LayoutBlocks(const BlockLayout& layout, std::span<double> values) : layout_(layout), values_(values) {}

  std::size_t find(const BlockKey& key) const
  {
    const std::size_t i = layout_.find(key);
    if (i == layout_.keys.size() && layout_.active_v_neighbours.empty())
      throw std::invalid_argument("the layout lacks a block of the exchange matrix");
    return i;
  }

  std::span<double> at(const BlockKey& key) const
  {
    const std::size_t i = find(key);
    return i == layout_.keys.size() ? std::span<double>() : block(i);
  }

  // The block of index i in the layout.
  std::span<double> block(std::size_t i) const
  {
    return values_.subspan(layout_.offset[i],layout_.offset[i+1]-layout_.offset[i]);
  }

  const BlockLayout& layout() const noexcept { return layout_; }

 private:
  const BlockLayout& layout_;
  std::span<double> values_;
};

// Calls visit(e, f) once for every two elements e and f of an array in the
// layout that are equal in a matrix with M_xy(R) = M_yx(-R)^T.
template <class Visit>
void for_mirrored(const System& system, const BlockLayout& layout, Visit visit)
{
  check(system,layout);
  for (std::size_t i = 0; i < layout.keys.size(); ++i) {
    const BlockKey& key = layout.keys[i];
    const std::size_t j = layout.find(BlockKey{key.column,key.row,{-key.cell[0],-key.cell[1],-key.cell[2]}});
    if (j == layout.keys.size()) throw std::invalid_argument("the layout lacks the mirror image of a block");
    if (j < i) continue;                               // visited from the other block
    const std::size_t rows = system.orbital_count[static_cast<std::size_t>(key.row)];
    const std::size_t columns = system.orbital_count[static_cast<std::size_t>(key.column)];
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t c = (i == j ? r+1 : 0); c < columns; ++c)
        visit(layout.offset[i]+r*columns+c,layout.offset[j]+c*rows+r);
  }
}

// ---- Gamma form ------------------------------------------------------------

// The sites fold onto the atoms of the unit cell: all images of an atom
// address the same orbitals.  The contribution of a centre is linear in the
// V block of a neighbour and in the columns of the T blocks, so the folding
// is done before the products.  The V blocks of the images of an atom are
// added up, and so are the columns of the T blocks that belong to one
// orbital.  A cell that is smaller than the cutoffs then costs the products
// of a V neighbour once for every atom among the V neighbours instead of
// once for every image, and no array has more than N columns.
class GammaSink {
 public:
  GammaSink(const System& system, std::size_t a, double factor, std::span<double> k,
            const std::vector<std::size_t>& offset, bool half = false)
      : system_(system), a_(a), factor_(factor), k_(k), offset_(offset), n_(offset.back()), half_(half),
        folded_(system.orbital_count.size())
  {
    // The groups: the atoms among the V neighbours, in the order of their
    // first appearance.  The half build takes the atoms b >= a, and half the
    // group of the centre itself, which comes first.
    std::vector<std::size_t> group(system.orbital_count.size(),none);
    for (std::size_t ib = 0; ib < system.v_neighbours[a].size(); ++ib) {
      const std::size_t b = static_cast<std::size_t>(system.v_neighbours[a][ib].atom);
      if (half && b < a) continue;
      const std::vector<double>& block = system.v[a][ib];
      if (group[b] == none) {
        group[b] = atoms_.size();
        atoms_.push_back(b);
        v_.push_back(block);
      } else {
        std::vector<double>& sum = v_[group[b]];
        for (std::size_t e = 0; e < block.size(); ++e) sum[e] += block[e];
      }
    }
    if (half)
      for (double& value : v_.front()) value *= 0.5;
  }

  std::size_t groups() const noexcept { return atoms_.size(); }
  std::size_t atom(std::size_t g) const { return atoms_[g]; }
  const double* v(std::size_t g) const { return v_[g].data(); }
  // The ratio of v(g) to the sum of the stored V blocks of the group: the
  // group of the centre comes first and has half of it in the half build.
  double v_scale(std::size_t g) const { return half_ && g == 0 ? 0.5 : 1.0; }
  const double* t(std::size_t atom)
  {
    const Folded& f = folded(atom);
    return f.t.empty() ? system_.t[atom].data() : f.t.data();
  }
  std::size_t width(std::size_t atom) { return folded(atom).columns.column.size(); }

  // The orbitals of loc(A): the rows of D[loc(A), .] and of the last result.
  const std::vector<std::size_t>& rows() { return folded(a_).columns.column; }
  const GroupColumns& columns(std::size_t g) { return folded(atoms_[g]).columns; }
  // The orbital of every column of the folded T blocks of an atom.
  const std::vector<std::size_t>& orbitals(std::size_t atom) { return folded(atom).columns.column; }

  void first(std::size_t g, const double* values, const DenseBackend& backend)
  {
    const std::size_t b = atoms_[g], ua = system_.orbital_count[a_], ub = system_.orbital_count[b];
    backend.add_rows(k_.data()+offset_[a_]*n_+offset_[b],n_,values,ub,ua,ub,factor_);
  }

  void second(std::size_t g, const double* values, const DenseBackend&)
  {
    const std::vector<std::size_t>& column = folded(atoms_[g]).columns.column;
    const std::size_t ua = system_.orbital_count[a_], lb = column.size();
    for (std::size_t mu = 0; mu < ua; ++mu)
      for (std::size_t l = 0; l < lb; ++l) k_[(offset_[a_]+mu)*n_+column[l]] += factor_*values[mu*lb+l];
  }

  // The orbitals of loc(A) are different rows of K: the pieces of the rows
  // add to different memory, and every element receives one addition.
  void last(const double* values, const DenseBackend& backend, std::size_t pieces)
  {
    const std::vector<std::size_t>& row = folded(a_).columns.column;
    backend.parallel_for(pieces,[&](std::size_t c) {
      for (std::size_t lambda = c*row.size()/pieces; lambda < (c+1)*row.size()/pieces; ++lambda)
        backend.add_row(k_.data()+row[lambda]*n_,values+lambda*n_,n_,factor_);
    });
  }

 private:
  static constexpr std::size_t none = static_cast<std::size_t>(-1);

  // The T blocks of an atom with one column for every orbital of loc(atom).
  struct Folded {
    GroupColumns columns;              // the orbital of every column, all positive
    std::vector<double> t;             // empty if no two C neighbours are images of one atom:
                                       // the stored T blocks have these columns already
  };

  // Made on first use: one centre needs its own blocks and those of its V
  // neighbours only.
  const Folded& folded(std::size_t x)
  {
    Folded& f = folded_[x];
    if (!f.columns.column.empty()) return f;
    const std::vector<Site>& loc = system_.c_neighbours[x];
    std::vector<std::size_t> begin(system_.orbital_count.size(),none);   // first column of every atom
    bool images = false;
    for (const Site& site : loc) {
      const std::size_t c = static_cast<std::size_t>(site.atom);
      if (begin[c] != none) {
        images = true;
        continue;
      }
      begin[c] = f.columns.column.size();
      for (std::size_t lambda = 0; lambda < system_.orbital_count[c]; ++lambda) f.columns.column.push_back(offset_[c]+lambda);
    }
    if (images) {
      const std::size_t rows = system_.abf_count[x]*system_.orbital_count[x];
      const std::size_t ell = system_.c_offset[x].back(), width = f.columns.column.size();
      f.t.assign(rows*width,0.0);
      for (std::size_t row = 0; row < rows; ++row) {
        const double* source = system_.t[x].data()+row*ell;
        double* target = f.t.data()+row*width;
        for (std::size_t i = 0; i < loc.size(); ++i) {
          const std::size_t c = static_cast<std::size_t>(loc[i].atom);
          const std::size_t from = system_.c_offset[x][i];
          for (std::size_t lambda = 0; lambda < system_.orbital_count[c]; ++lambda)
            target[begin[c]+lambda] += source[from+lambda];
        }
      }
    }
    return f;
  }

  const System& system_;
  std::size_t a_;
  double factor_;
  std::span<double> k_;
  const std::vector<std::size_t>& offset_;
  std::size_t n_;
  bool half_;
  std::vector<std::size_t> atoms_;         // the atom of every group
  std::vector<std::vector<double>> v_;     // sum of the V blocks of the images of that atom
  std::vector<Folded> folded_;
};

// D[loc(A), .] of a dense matrix: the rows of the orbitals of loc(A).
std::vector<double> gathered_rows(std::span<const double> density, std::size_t n, const std::vector<std::size_t>& row)
{
  std::vector<double> dloc(row.size()*n);
  for (std::size_t lambda = 0; lambda < row.size(); ++lambda)
    std::copy_n(density.begin()+static_cast<std::ptrdiff_t>(row[lambda]*n),n,
                dloc.begin()+static_cast<std::ptrdiff_t>(lambda*n));
  return dloc;
}

// The same rows in pieces, which a loop of the backend may run at the same
// time.  Every row is copied whole, so every element is written.
std::unique_ptr<double[]> gathered_rows(std::span<const double> density, std::size_t n,
                                        const std::vector<std::size_t>& row, const DenseBackend& backend,
                                        std::size_t pieces)
{
  std::unique_ptr<double[]> dloc(new double[row.size()*n]);
  backend.parallel_for(pieces,[&](std::size_t c) {
    for (std::size_t lambda = c*row.size()/pieces; lambda < (c+1)*row.size()/pieces; ++lambda)
      std::copy_n(density.data()+row[lambda]*n,n,dloc.get()+lambda*n);
  });
  return dloc;
}

void check_dense(std::size_t n, std::size_t size, const char* what)
{
  if (size != n*n) throw std::invalid_argument(what);
}

// The derivative with respect to rows of the stored T blocks of atom x, in
// the layout of System::t[x], from that with respect to the same rows of
// its folded T blocks (GammaSink), whose columns are the orbitals given:
// every stored column takes the value of the folded column of its orbital.
std::vector<double> unfolded_t(const System& system, std::size_t x, const std::vector<std::size_t>& offset,
                               const std::vector<std::size_t>& orbitals, const double* folded, std::size_t rows)
{
  const std::size_t ell = system.c_offset[x].back(), width = orbitals.size();
  std::vector<std::size_t> position(offset.back(),0);
  for (std::size_t l = 0; l < width; ++l) position[orbitals[l]] = l;
  const std::vector<std::size_t> stored = folded_columns(system,offset,x);
  std::vector<double> t(rows*ell);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t l = 0; l < ell; ++l) t[r*ell+l] = folded[r*width+position[stored[l]]];
  return t;
}

// The derivatives of the ABFs first <= P < last of a centre atom in the
// layout of System::t[atom] and System::v[atom], from those of the folded
// arrays of the Gamma form (centre_derivatives() with a GammaSink): the
// images of an atom among the C neighbours share a column of the folded T
// blocks, the images among the V neighbours a group.  The half form has no
// group for the atoms below the centre, whose V neighbours get empty
// arrays, and folded_w, the parts through W in the folded T blocks of the
// atoms, which become w.
CentreGradient unfolded_gradient(const System& system, std::size_t atom, std::size_t first, std::size_t last,
                                 GammaSink& sink, const std::vector<std::size_t>& offset,
                                 const std::vector<double>& folded_t, const std::vector<std::vector<double>>& grouped_v,
                                 const std::vector<std::vector<double>>* folded_w = nullptr)
{
  constexpr std::size_t none = static_cast<std::size_t>(-1);
  const std::size_t atoms = system.orbital_count.size();
  CentreGradient gradient;
  gradient.t = unfolded_t(system,atom,offset,sink.rows(),folded_t.data(),(last-first)*system.orbital_count[atom]);
  std::vector<std::size_t> group(atoms,none);
  for (std::size_t g = 0; g < sink.groups(); ++g) group[sink.atom(g)] = g;
  const std::vector<Site>& neighbours = system.v_neighbours[atom];
  gradient.v.resize(neighbours.size());
  for (std::size_t ib = 0; ib < neighbours.size(); ++ib) {
    const std::size_t g = group[static_cast<std::size_t>(neighbours[ib].atom)];
    if (g != none) gradient.v[ib] = grouped_v[g];
  }
  if (folded_w != nullptr) {
    gradient.w.resize(atoms);
    for (std::size_t x = 0; x < atoms; ++x)
      if (!(*folded_w)[x].empty())
        gradient.w[x] = unfolded_t(system,x,offset,sink.orbitals(x),(*folded_w)[x].data(),
                                   system.abf_count[x]*system.orbital_count[x]);
  }
  return gradient;
}

// ---- the device (section 11) ------------------------------------------------
//
// One call of the library builds the contributions of its centre atoms on the
// device.  D, K, the T blocks of all atoms and a zero stay there for the
// call; the arrays of one centre are made for the largest centre and used by
// every centre in turn.  A call can hold a part of the ABFs of a centre
// (CentrePart): the arrays then have the ABFs of the part, as on the host.
// The device has the arrays of centre_contribution() in other layouts, so
// that no array is turned:
//   G and the bracket   [P][mu][column]   (the result of G = T D as it is)
//   W                   [P][nu][l]        (the result of W = V T as it is)
//   Wn                  [nu][P][l]        (a copy of W)
//   Gg                  [mu][P][l] = G[P][mu][column_l]
//   GBp                 [mu][P][nu] = Gg[mu][P][nu], nu < u_b
// and the four terms of a V neighbour are one product each for all ABFs:
//   (i)   first [mu][nu]      = sum_(P,l)  Gg[mu][(P,l)] Wn[nu][(P,l)]
//   (ii)  second [mu][l]      = sum_(P,nu) GBp[mu][(P,nu)] W[(P,nu)][l]
//   (iii) X3 [(nu,P)][mu]     = sum_l Wn[(nu,P)][l] D[A, loc(B)][mu][l]
//   (iv)  X4 [mu][(P,l)]      = sum_nu D[A, B][nu][mu] Wn[nu][(P,l)]
// X3 is added to the bracket at the columns of B and then X4 at the columns
// of loc(B), the order of the host.  K receives term (i), term (ii) and the
// last product in the order of the host as well.

// A function of the device failed or found no room: the call goes back to
// the host.
struct DeviceStop {};

// The work of one call on the device.  The memory goes back when the object
// ends; work that may still run on it is finished first.
class DeviceWork {
 public:
  explicit DeviceWork(const OpenMXExxDevice& device) noexcept : device_(device) {}
  DeviceWork(const DeviceWork&) = delete;
  DeviceWork& operator=(const DeviceWork&) = delete;
  ~DeviceWork()
  {
    if (pending_) (void)device_.finish(device_.context);
    for (void* pointer : blocks_) device_.release(device_.context,pointer);
  }

  template <class T>
  T* allocate(std::size_t count)
  {
    if (count>std::numeric_limits<std::size_t>::max()/sizeof(T)) throw DeviceStop();
    blocks_.reserve(blocks_.size()+1);   // push_back below does not throw
    void* pointer = device_.allocate(device_.context,std::max<std::size_t>(count,1)*sizeof(T));
    if (pointer == nullptr) throw DeviceStop();
    blocks_.push_back(pointer);
    return static_cast<T*>(pointer);
  }

  // Uploads share the device queue. Borrowed sources and the buffers below
  // stay alive even when the destructor must drain a failing call.
  void upload(void* target, const void* source, std::size_t bytes)
  {
    if (bytes == 0) return;
    pending_ = true;
    if (device_.upload(device_.context,target,source,bytes) != 0) throw DeviceStop();
  }
  void download(void* target, const void* source, std::size_t bytes)
  {
    if (bytes > 0 && device_.download(device_.context,target,source,bytes) != 0) throw DeviceStop();
  }
  // finish waits for the work also when it reports a failure: it is called
  // once.
  void finish()
  {
    pending_ = false;
    if (device_.finish(device_.context) != 0) throw DeviceStop();
  }

  // C = alpha A B, alpha A B^T and alpha A^T B of row-major arrays without
  // padding, as the products of DenseBackend with beta = 0.
  void multiply(std::size_t m, std::size_t n, std::size_t k, const double* a, const double* b, double* c,
                double alpha = 1.0)
  {
    gemm('N','N',n,m,k,alpha,b,n,a,k,c,n);
  }
  void multiply_transposed(std::size_t m, std::size_t n, std::size_t k, const double* a, const double* b, double* c,
                           double alpha = 1.0)
  {
    gemm('T','N',n,m,k,alpha,b,k,a,k,c,n);
  }
  void transposed_multiply(std::size_t m, std::size_t n, std::size_t k, const double* a, const double* b, double* c,
                           double alpha = 1.0)
  {
    gemm('N','T',n,m,k,alpha,b,n,a,m,c,n);
  }

  // One side of a move: the offset of row r is r stride or rows[r], that of
  // column c is c step or columns[c]; the lists are in device memory.
  struct Side {
    long long stride = 0;
    const long long* rows = nullptr;
    long long step = 1;
    const long long* columns = nullptr;
  };

  struct CentreUpload {
    std::vector<long long> list;
    std::vector<int> lengths;
    std::vector<double> v;
  } centre_upload, spare_upload;

  // target(r, c) = alpha source(r, c), or += with add, for r < rows and c <
  // length[r] (columns without lengths; columns is the largest length).
  void move(std::size_t rows, std::size_t columns, const int* length, double alpha, bool add, double* target,
            const Side& to, const double* source, const Side& from)
  {
    if (rows == 0 || columns == 0) return;
    if (rows > static_cast<std::size_t>(INT_MAX) || columns > static_cast<std::size_t>(INT_MAX)) throw DeviceStop();
    const OpenMXExxDeviceIndex t{to.stride,to.rows,to.step,to.columns};
    const OpenMXExxDeviceIndex s{from.stride,from.rows,from.step,from.columns};
    pending_ = true;
    if (device_.move(device_.context,static_cast<int>(rows),static_cast<int>(columns),length,alpha,add ? 1 : 0,target,
                     &t,source,&s) != 0)
      throw DeviceStop();
  }

 private:
  void gemm(char transa, char transb, std::size_t m, std::size_t n, std::size_t k, double alpha, const double* a,
            std::size_t lda, const double* b, std::size_t ldb, double* c, std::size_t ldc)
  {
    if (m == 0 || n == 0) return;
    const std::size_t limit = static_cast<std::size_t>(INT_MAX);
    if (m > limit || n > limit || k > limit || lda > limit || ldb > limit || ldc > limit) throw DeviceStop();
    const auto narrow = [](std::size_t value) { return static_cast<int>(std::max<std::size_t>(value,1)); };
    pending_ = true;
    if (device_.dgemm(device_.context,transa,transb,static_cast<int>(m),static_cast<int>(n),static_cast<int>(k),alpha,
                      a,narrow(lda),b,narrow(ldb),0.0,c,narrow(ldc)) != 0)
      throw DeviceStop();
  }

  const OpenMXExxDevice& device_;
  std::vector<void*> blocks_;
  bool pending_ = false;
};

// A V neighbour of a centre atom on the device: group g of the sink.
struct DeviceGroup {
  std::size_t atom = 0;                    // B
  const double* v = nullptr;               // its V block on the host, n_P x n_Q
  double v_scale = 1.0;                    // v over the stored V block (Sink::v_scale())
  std::vector<long long> column;           // the column of D of every column l of the T blocks of B
  // Folded columns (fold_columns()) with a negative sign, or with a column
  // of D for two columns l: the gathers of Gg and D[A, loc(B)] and term
  // (iv) go in moves of lists, each with one sign and different columns of
  // D, which column_moves() makes.  Empty: one move with `column`.
  struct Moved {
    double alpha;
    std::vector<long long> l, column;
  };
  std::vector<Moved> moved;
  double sign = 1.0;                       // of the columns of B itself
  long long first = 0, first_stride = 0;   // term (i): row mu of K at first + mu first_stride
  // Term (ii): rows (site of loc(B), mu) with lists in the site form, or row
  // mu at second + mu second_stride and the columns `column` in the Gamma form.
  std::vector<long long> second_stored, second_local;
  std::vector<int> second_length;
  std::size_t second_longest = 0;          // the largest of second_length
  long long second = 0, second_stride = 0;
};

// What one centre atom needs on the device, from the sink.
struct DeviceCentre {
  std::size_t s = 0;                      // columns of D[loc(A), .]
  // Site form: the rows of D[loc(A), S] with lists (SiteSink::device_rows()).
  std::vector<long long> local, stored;
  std::vector<int> length;
  std::vector<std::size_t> begin;
  std::size_t longest = 0;                // the largest of length
  bool missing_density_blocks = false;
  // Gamma form: the offset in D and K of the row of every row of D[loc(A), .].
  std::vector<long long> row;
  std::vector<DeviceGroup> groups;
};

// The moves of the columns of a group (DeviceGroup::moved): the k-th
// appearance of a column of D goes to layer k, and a layer to one move for
// each sign.  A move with add then adds to different columns of D, and the
// additions to one column follow the order of l, as on the host.  Empty
// when every sign is positive and no column of D appears twice.
std::vector<DeviceGroup::Moved> column_moves(const GroupColumns& columns, std::vector<std::size_t>& seen)
{
  const std::vector<std::size_t>& column = columns.column;
  std::size_t layers = 0;
  for (const std::size_t c : column) layers = std::max(layers,++seen[c]);
  for (const std::size_t c : column) seen[c] = 0;
  if (layers <= 1 && columns.negative.empty()) return {};

  std::vector<DeviceGroup::Moved> moved(2*layers);
  for (std::size_t l = 0; l < column.size(); ++l) {
    const std::size_t c = column[l], layer = seen[c]++;
    const bool negative = !columns.negative.empty() && columns.negative[l] != 0;
    DeviceGroup::Moved& move = moved[2*layer+static_cast<std::size_t>(negative)];
    move.alpha = negative ? -1.0 : 1.0;
    move.l.push_back(static_cast<long long>(l));
    move.column.push_back(static_cast<long long>(c));
  }
  for (const std::size_t c : column) seen[c] = 0;
  std::erase_if(moved,[](const DeviceGroup::Moved& move) { return move.l.empty(); });
  return moved;
}

// The sizes of the arrays of one centre atom on the device, and the
// multiplications m n k of its matrix products.  dt is the derivative with
// respect to the T blocks of the centre (the forces only), wq the largest T
// block of a group, n_Q u_b l_B (the half form only).  products counts G =
// T D, the last product and the four terms of every group, which a build
// and the derivatives share; v_products counts one product of the size of
// W = V T_B for every group, of which a build has one, the derivatives two
// (W and dv) and the half form of the derivatives three (and V^T H).
struct DeviceSizes {
  std::size_t g = 0, dloc = 0, w = 0, gg = 0, gbp = 0, dl = 0, dba = 0, first = 0, second = 0, x3 = 0, dt = 0;
  std::size_t wq = 0, w_panel = 0;
  std::size_t v = 0, list = 0, length = 0;
  double products = 0.0, v_products = 0.0, largest_product = 0.0;

  // The sizes of a call with the centres of both: the arrays take the larger
  // size, and the multiplications add up.
  void widen(const DeviceSizes& other)
  {
    g = std::max(g,other.g);
    dloc = std::max(dloc,other.dloc);
    w = std::max(w,other.w);
    w_panel = std::max(w_panel,other.w_panel);
    gg = std::max(gg,other.gg);
    gbp = std::max(gbp,other.gbp);
    dl = std::max(dl,other.dl);
    dba = std::max(dba,other.dba);
    first = std::max(first,other.first);
    second = std::max(second,other.second);
    x3 = std::max(x3,other.x3);
    dt = std::max(dt,other.dt);
    wq = std::max(wq,other.wq);
    v = std::max(v,other.v);
    list = std::max(list,other.list);
    length = std::max(length,other.length);
    products += other.products;
    v_products += other.v_products;
    largest_product = std::max(largest_product,other.largest_product);
  }
};

// The sizes of np ABFs of centre a with the columns s, the width ell of
// loc(A), the groups (atom, width of loc(B), sites of loc(B), and the
// entries of the lists of DeviceGroup::moved at most) and the rows of the
// gathered D (site form; 0 in the Gamma form).
DeviceSizes device_sizes(const System& system, std::size_t a, std::size_t np, std::size_t s, std::size_t ell,
                         const std::vector<std::array<std::size_t,4>>& groups, std::size_t gathered_rows, bool site)
{
  const std::size_t ua = system.orbital_count[a];
  const auto product = [](std::size_t m, std::size_t n, std::size_t k) {
    return static_cast<double>(m)*static_cast<double>(n)*static_cast<double>(k);
  };
  DeviceSizes z;
  z.g = np*ua*s;
  z.dloc = ell*s;
  z.dt = np*ua*ell;
  z.largest_product = product(np*ua,s,ell);
  z.products = 2.0*z.largest_product;              // G = T D and the last product (dt for the derivatives)
  z.list = site ? 2*gathered_rows : ell;
  z.length = site ? gathered_rows : 0;
  z.list += ua*np;                                  // the rows of G in the order (mu, P)
  std::size_t next_batch = 0;
  for (std::size_t which = 0; which < groups.size(); ++which) {
    const auto& group = groups[which];
    const std::size_t b = group[0], lb = group[1], sites = group[2];
    const std::size_t nq = system.abf_count[b], ub = system.orbital_count[b];
    // W = V T_B, and the four terms, which have the same size.
    const double term_product = product(ua,ub,np*lb), w_product = product(np,ub*lb,nq);
    z.products += 4.0*term_product;
    z.v_products += w_product;
    z.largest_product = std::max({z.largest_product,term_product,w_product});
    if (which == next_batch) {
      const std::size_t count = v_batch_count(which,groups.size(),np,ub*lb,
        [&groups](std::size_t index) { return groups[index][0]; });
      next_batch += count;
      z.w_panel = std::max(z.w_panel,count*np*ub*lb);
      z.largest_product = std::max(z.largest_product,w_product*static_cast<double>(count));
    }
    z.w = std::max(z.w,np*ub*lb);
    z.gg = std::max(z.gg,ua*np*lb);
    z.gbp = std::max(z.gbp,ua*np*ub);
    z.dl = std::max(z.dl,ua*lb);
    z.dba = std::max(z.dba,ub*ua);
    z.first = std::max(z.first,ua*ub);
    z.second = std::max(z.second,ua*lb);
    z.x3 = std::max(z.x3,ub*np*ua);
    z.wq = std::max(z.wq,nq*ub*lb);
    z.v += np*nq;
    z.list += lb+ub*np+(site ? 2*sites*ua : 0)+group[3];
    z.length += site ? sites*ua : 0;
  }
  return z;
}

// What a call on the device computes: the contributions to K (a build) or
// the derivatives of E_x with respect to the blocks (the forces), in the
// whole form or in the half form.
enum class DeviceUse { build, derivatives, half_derivatives };

// The multiplications of all matrix products of a call with the sizes z,
// which the device is asked to take (OpenMXExxDevice::accept).
double device_multiplications(const DeviceSizes& z, DeviceUse use)
{
  const double v_count = use == DeviceUse::build ? 1.0 : use == DeviceUse::derivatives ? 2.0 : 3.0;
  return z.products+v_count*z.v_products;
}

// The arrays of a call on the device.  A build has K and the terms (i) and
// (ii); the derivatives have H, a second array for its first part, dt and
// dv (the derivative with respect to the V blocks of the groups, in the
// layout of v) instead.  The half form adds dtw, the parts through W of the
// T blocks of all atoms in the layout of t, and dtq for the product of one
// group.
struct DeviceArrays {
  double *density = nullptr, *k = nullptr, *t = nullptr, *zero = nullptr, *v = nullptr;
  double *g = nullptr, *bracket = nullptr, *dloc = nullptr, *w = nullptr, *wn = nullptr, *gg = nullptr, *x4 = nullptr;
  double *gbp = nullptr, *dl = nullptr, *dba = nullptr, *first = nullptr, *second = nullptr, *x3 = nullptr;
  double *h = nullptr, *hx = nullptr, *dt = nullptr, *dv = nullptr, *dtw = nullptr, *dtq = nullptr;
  long long* list = nullptr;
  int* length = nullptr;
  std::vector<std::size_t> t_offset;      // of the T blocks of every atom in t
  DeviceSizes capacity;                   // of the arrays of one centre

  DeviceArrays(DeviceWork& work, const DeviceSizes& z, std::size_t elements, const std::vector<std::size_t>& t_size,
               DeviceUse use = DeviceUse::build)
      : capacity(z)
  {
    const bool build = use == DeviceUse::build;
    t_offset.assign(1,0);
    for (const std::size_t size : t_size) t_offset.push_back(t_offset.back()+size);
    density = work.allocate<double>(elements);
    if (build) k = work.allocate<double>(elements);
    t = work.allocate<double>(t_offset.back());
    zero = work.allocate<double>(1);
    v = work.allocate<double>(z.v);
    g = work.allocate<double>(z.g);
    bracket = work.allocate<double>(z.g);
    dloc = work.allocate<double>(z.dloc);
    w = work.allocate<double>(z.w_panel);
    wn = work.allocate<double>(z.w);
    gg = work.allocate<double>(z.gg);
    x4 = work.allocate<double>(z.gg);
    gbp = work.allocate<double>(z.gbp);
    dl = work.allocate<double>(z.dl);
    dba = work.allocate<double>(z.dba);
    if (build) {
      first = work.allocate<double>(z.first);
      second = work.allocate<double>(z.second);
    }
    x3 = work.allocate<double>(z.x3);
    if (!build) {
      h = work.allocate<double>(z.w);
      hx = work.allocate<double>(z.w);
      dt = work.allocate<double>(z.dt);
      dv = work.allocate<double>(z.v);
    }
    if (use == DeviceUse::half_derivatives) {
      dtw = work.allocate<double>(t_offset.back());
      dtq = work.allocate<double>(z.wq);
    }
    list = work.allocate<long long>(z.list);
    length = work.allocate<int>(z.length);
  }

  // The device memory of these arrays, in bytes, as the allocations count it.
  static std::size_t bytes(const DeviceSizes& z, std::size_t elements, std::size_t t_total,
                           DeviceUse use = DeviceUse::build)
  {
    // In allocation order. An unrepresentable request must be rejected
    // before any device storage or transfers can be published.
    constexpr auto limit=std::numeric_limits<std::size_t>::max();
    std::size_t total=0;
    const auto add=[&](std::size_t count,std::size_t width=sizeof(double)) {
      count=std::max<std::size_t>(count,1);
      if (count>(limit-total)/width) total=limit;
      else total+=count*width;
    };
    add(elements);
    if (use==DeviceUse::build) add(elements);
    add(t_total);add(1);add(z.v);add(z.g);add(z.g);add(z.dloc);
    add(z.w_panel);add(z.w);add(z.gg);add(z.gg);add(z.gbp);add(z.dl);add(z.dba);
    if (use==DeviceUse::build) {add(z.first);add(z.second);}
    add(z.x3);
    if (use!=DeviceUse::build) {add(z.w);add(z.w);add(z.dt);add(z.v);}
    if (use==DeviceUse::half_derivatives) {add(t_total);add(z.wq);}
    add(z.list,sizeof(long long));add(z.length,sizeof(int));
    return total;
  }
};

// Where the lists of a part of a centre atom lie in d.list and d.length,
// and the V block of every group in d.v.
struct DeviceLists {
  std::size_t local = 0, stored = 0, gathered = 0, row = 0, g_rows = 0;
  struct Group {
    std::size_t column, w_rows, second_stored, second_local, second_length, v;
    std::vector<std::array<std::size_t,2>> moved;   // the lists l and column of every move
  };
  std::vector<Group> groups;
};

// A build uses a separate host panel and device slice for each centre
// in flight. Derivatives finish before the host consumes each part.
DeviceLists upload_lists(const System& system, const CentrePart& share, const DeviceCentre& c, DeviceArrays& d,
                         DeviceWork& work)
{
  const std::size_t np = share.last-share.first, ua = system.orbital_count[share.atom], s = c.s;
  const bool site = c.row.empty();

  // The lists, in one array: append() gives the offset of a list in it.
  auto& [list,length,v] = work.centre_upload;
  list.clear();
  length.clear();
  v.clear();
  const auto append = [&list](const std::vector<long long>& values) {
    const std::size_t at = list.size();
    list.insert(list.end(),values.begin(),values.end());
    return at;
  };
  const auto append_length = [&length](const std::vector<int>& values) {
    const std::size_t at = length.size();
    length.insert(length.end(),values.begin(),values.end());
    return at;
  };
  DeviceLists at;
  if (site) {
    at.local = append(c.local);
    at.stored = append(c.stored);
    at.gathered = append_length(c.length);
  } else {
    at.row = append(c.row);
  }
  std::vector<long long> order(ua*np);             // the row of G of every row (mu, P) of Gg
  for (std::size_t mu = 0; mu < ua; ++mu)
    for (std::size_t p = 0; p < np; ++p) order[mu*np+p] = static_cast<long long>((p*ua+mu)*s);
  at.g_rows = append(order);
  at.groups.resize(c.groups.size());
  for (std::size_t ib = 0; ib < c.groups.size(); ++ib) {
    const DeviceGroup& group = c.groups[ib];
    const std::size_t b = group.atom, ub = system.orbital_count[b], lb = group.column.size();
    at.groups[ib].column = append(group.column);
    std::vector<long long> w_rows(ub*np);            // the row of W of every row (nu, P) of Wn
    for (std::size_t nu = 0; nu < ub; ++nu)
      for (std::size_t p = 0; p < np; ++p) w_rows[nu*np+p] = static_cast<long long>((p*ub+nu)*lb);
    at.groups[ib].w_rows = append(w_rows);
    at.groups[ib].second_stored = append(group.second_stored);
    at.groups[ib].second_local = append(group.second_local);
    at.groups[ib].second_length = append_length(group.second_length);
    for (const DeviceGroup::Moved& move : group.moved) at.groups[ib].moved.push_back({append(move.l),append(move.column)});
    at.groups[ib].v = v.size();
    const std::size_t nq = system.abf_count[b];
    v.insert(v.end(),group.v+share.first*nq,group.v+share.last*nq);       // the rows of the ABFs of the part
  }
  if (list.size() > d.capacity.list || length.size() > d.capacity.length || v.size() > d.capacity.v)
    throw std::logic_error("the lists of a centre atom do not fit their arrays on the device");
  work.upload(d.list,list.data(),list.size()*sizeof(long long));
  work.upload(d.length,length.data(),length.size()*sizeof(int));
  work.upload(d.v,v.data(),v.size()*sizeof(double));
  return at;
}

// D[loc(A), .] of a part of a centre atom from D on the device, and G =
// T D[loc(A), .]; the bracket is set to zero.
void device_start(const System& system, const CentrePart& share, const DeviceCentre& c, const DeviceLists& at,
                  DeviceArrays& d, DeviceWork& work)
{
  const std::size_t a = share.atom, np = share.last-share.first, ua = system.orbital_count[a], s = c.s;
  const std::size_t rows = np*ua;
  const bool site = c.row.empty();
  const std::size_t ell = site ? system.c_offset[a].back() : c.row.size();
  using Side = DeviceWork::Side;
  const Side zero{0,nullptr,0,nullptr};              // every element reads d.zero[0]
  const double* ta = d.t+d.t_offset[a]+share.first*ua*ell;              // the rows of the ABFs of the part
  if (site) {                                        // D[loc(A), S] from the layout
    if (c.missing_density_blocks)
      work.move(ell,s,nullptr,1.0,false,d.dloc,Side{static_cast<long long>(s),nullptr,1,nullptr},d.zero,zero);
    work.move(c.local.size(),c.longest,d.length+at.gathered,1.0,false,d.dloc,Side{0,d.list+at.local,1,nullptr},
              d.density,Side{0,d.list+at.stored,1,nullptr});
  }
  else                                               // D[loc(A), .] from the rows of D
    work.move(ell,s,nullptr,1.0,false,d.dloc,Side{static_cast<long long>(s),nullptr,1,nullptr},d.density,
              Side{0,d.list+at.row,1,nullptr});
  work.multiply(rows,s,ell,ta,d.dloc,d.g);                            // G = T D[loc(A), .]
  work.move(rows,s,nullptr,1.0,false,d.bracket,Side{static_cast<long long>(s),nullptr,1,nullptr},d.zero,zero);
}

struct DeviceVBatch { std::size_t first = 0, end = 0; };

// The arrays of group ib that the build and the derivatives share: W = V T_B,
// Wn, Gg, GBp, D[A, loc(B)] and D[A, B], and terms (iii) and (iv) added to
// the bracket.  Terms (i) and (ii) are left in d.first and d.second for the
// build.
void device_group(const System& system, const CentrePart& share, const DeviceCentre& c, const DeviceLists& at,
                  std::size_t ib, DeviceUse use, DeviceArrays& d, DeviceWork& work, DeviceVBatch& batch)
{
  const std::size_t np = share.last-share.first, ua = system.orbital_count[share.atom], s = c.s;
  const DeviceGroup& group = c.groups[ib];
  const std::size_t b = group.atom, nq = system.abf_count[b], ub = system.orbital_count[b], lb = group.column.size();
  using Side = DeviceWork::Side;
  const auto signed_size = [](std::size_t value) { return static_cast<long long>(value); };
  const long long* column = d.list+at.groups[ib].column;
  const std::vector<std::array<std::size_t,2>>& moved = at.groups[ib].moved;
  // V rows are already consecutive in the uploaded panel. Reuse T_B across
  // the panel GEMM and consume the W slices in the original image order.
  if (ib == batch.end) {
    const std::size_t count = v_batch_count(ib,c.groups.size(),np,ub*lb,
      [&c](std::size_t index) { return c.groups[index].atom; });
    batch = {ib,ib+count};
    work.multiply(count*np,ub*lb,nq,d.v+at.groups[ib].v,d.t+d.t_offset[b],d.w);
  }
  const double* w = d.w+(ib-batch.first)*np*ub*lb;
  work.move(ub*np,lb,nullptr,1.0,false,d.wn,Side{signed_size(lb),nullptr,1,nullptr},w,
            Side{0,d.list+at.groups[ib].w_rows,1,nullptr});                                // Wn
  if (moved.empty())
    work.move(ua*np,lb,nullptr,1.0,false,d.gg,Side{signed_size(lb),nullptr,1,nullptr},d.g,
              Side{0,d.list+at.g_rows,1,column});                                          // Gg
  for (std::size_t m = 0; m < moved.size(); ++m)
    work.move(ua*np,group.moved[m].l.size(),nullptr,group.moved[m].alpha,false,d.gg,
              Side{signed_size(lb),nullptr,1,d.list+moved[m][0]},d.g,Side{0,d.list+at.g_rows,1,d.list+moved[m][1]});
  work.move(ua*np,ub,nullptr,1.0,false,d.gbp,Side{signed_size(ub),nullptr,1,nullptr},d.gg,
            Side{signed_size(lb),nullptr,1,nullptr});                                      // GBp
  if (moved.empty())
    work.move(ua,lb,nullptr,1.0,false,d.dl,Side{signed_size(lb),nullptr,1,nullptr},d.dloc,
              Side{signed_size(s),nullptr,1,column});                                      // D[A, loc(B)]
  for (std::size_t m = 0; m < moved.size(); ++m)
    work.move(ua,group.moved[m].l.size(),nullptr,group.moved[m].alpha,false,d.dl,
              Side{signed_size(lb),nullptr,1,d.list+moved[m][0]},d.dloc,Side{signed_size(s),nullptr,1,d.list+moved[m][1]});
  work.move(ub,ua,nullptr,group.sign,false,d.dba,Side{signed_size(ua),nullptr,1,nullptr},d.dloc,
            Side{0,column,signed_size(s),nullptr});                                        // D[A, B] as [nu][mu]
  if (use == DeviceUse::build) {
    work.multiply_transposed(ua,ub,np*lb,d.gg,d.wn,d.first);                               // (i)
    work.multiply(ua,lb,np*ub,d.gbp,w,d.second);                                           // (ii)
  }
  work.multiply_transposed(ub*np,ua,lb,d.wn,d.dl,d.x3);                                    // (iii)
  work.transposed_multiply(ua,np*lb,ub,d.dba,d.wn,d.x4);                                   // (iv)
  work.move(ub,np*ua,nullptr,group.sign,true,d.bracket,Side{0,column,signed_size(s),nullptr},d.x3,
            Side{signed_size(np*ua),nullptr,1,nullptr});                                   // bracket[., B] += X3
  if (moved.empty())
    work.move(ua*np,lb,nullptr,1.0,true,d.bracket,Side{0,d.list+at.g_rows,1,column},d.x4,
              Side{signed_size(lb),nullptr,1,nullptr});                                    // bracket[., loc(B)] += X4
  for (std::size_t m = 0; m < moved.size(); ++m)
    work.move(ua*np,group.moved[m].l.size(),nullptr,group.moved[m].alpha,true,d.bracket,
              Side{0,d.list+at.g_rows,1,d.list+moved[m][1]},d.x4,Side{signed_size(lb),nullptr,1,d.list+moved[m][0]});
}

// The contribution of the ABFs of a part of one centre atom on the device,
// factor times it added to K there.  The lists and the V blocks of the
// centre are uploaded first. The caller drains the queue before recycling
// any of the borrowed host or device panels.
void device_centre(const System& system, const CentrePart& share, double factor, const DeviceCentre& c,
                   DeviceArrays& d, DeviceWork& work)
{
  const std::size_t a = share.atom, np = share.last-share.first, ua = system.orbital_count[a], s = c.s;
  const std::size_t rows = np*ua;
  const bool site = c.row.empty();
  const std::size_t ell = site ? system.c_offset[a].back() : c.row.size();
  const DeviceLists at = upload_lists(system,share,c,d,work);
  device_start(system,share,c,at,d,work);

  using Side = DeviceWork::Side;
  const auto signed_size = [](std::size_t value) { return static_cast<long long>(value); };
  DeviceVBatch batch;
  for (std::size_t ib = 0; ib < c.groups.size(); ++ib) {
    device_group(system,share,c,at,ib,DeviceUse::build,d,work,batch);
    const DeviceGroup& group = c.groups[ib];
    const std::size_t ub = system.orbital_count[group.atom], lb = group.column.size();
    const long long* column = d.list+at.groups[ib].column;
    if (group.first >= 0)
      work.move(ua,ub,nullptr,factor,true,d.k+group.first,Side{group.first_stride,nullptr,1,nullptr},d.first,
                Side{signed_size(ub),nullptr,1,nullptr});                                   // K += (i)
    if (site)
      work.move(group.second_length.size(),group.second_longest,d.length+at.groups[ib].second_length,factor,true,d.k,
                Side{0,d.list+at.groups[ib].second_stored,1,nullptr},d.second,
                Side{0,d.list+at.groups[ib].second_local,1,nullptr});
    else
      work.move(ua,lb,nullptr,factor,true,d.k+group.second,Side{group.second_stride,nullptr,1,column},d.second,
                Side{signed_size(lb),nullptr,1,nullptr});                                   // K += (ii)
  }

  const double* ta = d.t+d.t_offset[a]+share.first*ua*ell;              // the rows of the ABFs of the part
  work.transposed_multiply(ell,s,rows,ta,d.bracket,d.dloc);           // the last result, over D[loc(A), .]
  if (site)
    // The rows of one site of loc(A) lie in different blocks; two sites can
    // add to one block, so the sites go one after the other, as on the host.
    for (std::size_t i = 0; i+1 < c.begin.size(); ++i) {
      const std::size_t first = c.begin[i], count = c.begin[i+1]-first;
      work.move(count,c.longest,d.length+at.gathered+first,factor,true,d.k,Side{0,d.list+at.stored+first,1,nullptr},
                d.dloc,Side{0,d.list+at.local+first,1,nullptr});
    }
  else
    work.move(ell,s,nullptr,factor,true,d.k,Side{0,d.list+at.row,1,nullptr},d.dloc,
              Side{signed_size(s),nullptr,1,nullptr});
}

// The derivatives of the ABFs of a part of one centre atom on the device, as
// centre_derivatives() computes them on the host: dt, rows x ell, and dv[g],
// n_P x n_Q for every group g, come back to the host.  The arrays of a V
// neighbour are those of the build, and H of all ABFs takes two products:
//   Hx [nu][(P,l)]  = sum_mu D[A, B][nu][mu] Gg[mu][(P,l)]       D[B, A] G_P[., loc(B)]
//   H  [(P,nu)][l]  = sum_mu GBp[mu][(P,nu)] D[A, loc(B)][mu][l] G_P[B, .] D[A, loc(B)]
// Hx is then added to H, which has the layout of W, and
//   dv[g] [P][Q]    = factor sum_(nu,l) H[P][(nu,l)] T_B[Q][(nu,l)]
// After the last group the bracket holds terms (iii) and (iv) of all groups:
//   dt [(P,mu)][lambda] = 2 factor sum_column bracket[(P,mu)][column] D[loc(A), .][lambda][column]
// The lists and the V blocks of the centre are uploaded first, and the work
// is finished before the results come back.
//
// With w, the half form of centre_derivatives(): the groups are those of the
// half build, dv[g] has the weight 2 factor s_g, and every group adds
//   dtw[B] [(Q,nu)][l] += 2 factor sum_P V[P][Q] H[P][(nu,l)]
// through dtq; the first group of an atom in the part copies instead of
// adding. Pack only reached atoms into dtw, in first-use order, so one
// download suffices even when the centre touches few atoms on this rank.
void device_derivatives(const System& system, const CentrePart& share, double factor, const DeviceCentre& c,
                        DeviceArrays& d, DeviceWork& work, std::vector<double>& staging,
                        std::vector<double>& dt, std::vector<std::vector<double>>& dv,
                        std::vector<std::vector<double>>* w = nullptr)
{
  const std::size_t a = share.atom, np = share.last-share.first, ua = system.orbital_count[a], s = c.s;
  const std::size_t rows = np*ua;
  const bool site = c.row.empty();
  const std::size_t ell = site ? system.c_offset[a].back() : c.row.size();
  const DeviceLists at = upload_lists(system,share,c,d,work);
  device_start(system,share,c,at,d,work);

  using Side = DeviceWork::Side;
  const auto signed_size = [](std::size_t value) { return static_cast<long long>(value); };
  constexpr auto absent = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> offsets(w != nullptr ? system.orbital_count.size() : 0,absent);
  std::size_t packed = 0;
  DeviceVBatch batch;
  for (std::size_t ib = 0; ib < c.groups.size(); ++ib) {
    device_group(system,share,c,at,ib,DeviceUse::derivatives,d,work,batch);
    const std::size_t b = c.groups[ib].atom, nq = system.abf_count[b], ub = system.orbital_count[b];
    const std::size_t lb = c.groups[ib].column.size();
    work.multiply(ub,np*lb,ua,d.dba,d.gg,d.hx);                                           // Hx
    work.transposed_multiply(np*ub,lb,ua,d.gbp,d.dl,d.h);                                 // H
    work.move(ub*np,lb,nullptr,1.0,true,d.h,Side{0,d.list+at.groups[ib].w_rows,1,nullptr},d.hx,
              Side{signed_size(lb),nullptr,1,nullptr});                                   // H += Hx
    const double weight = w == nullptr ? factor : 2.0*factor*c.groups[ib].v_scale;
    work.multiply_transposed(np,nq,ub*lb,d.h,d.t+d.t_offset[b],d.dv+at.groups[ib].v,weight);  // dv[g]
    if (w != nullptr) {
      work.transposed_multiply(nq,ub*lb,np,d.v+at.groups[ib].v,d.h,d.dtq,2.0*factor);       // V^T H
      const bool add = offsets[b] != absent;
      if (!add) {
        offsets[b] = packed;
        packed += d.t_offset[b+1]-d.t_offset[b];
      }
      work.move(nq*ub,lb,nullptr,1.0,add,d.dtw+offsets[b],Side{signed_size(lb),nullptr,1,nullptr},
                d.dtq,Side{signed_size(lb),nullptr,1,nullptr});                           // dtw[B] (+)= V^T H
    }
  }
  work.multiply_transposed(rows,ell,s,d.bracket,d.dloc,d.dt,2.0*factor);                  // dt
  work.finish();

  dt.resize(rows*ell);
  work.download(dt.data(),d.dt,dt.size()*sizeof(double));
  std::size_t total = 0;
  for (const DeviceGroup& group : c.groups) total += np*system.abf_count[group.atom];
  staging.resize(std::max(total,packed));
  work.download(staging.data(),d.dv,total*sizeof(double));
  dv.resize(c.groups.size());
  for (std::size_t ib = 0; ib < c.groups.size(); ++ib) {
    const auto from = staging.begin()+static_cast<std::ptrdiff_t>(at.groups[ib].v);
    dv[ib].assign(from,from+static_cast<std::ptrdiff_t>(np*system.abf_count[c.groups[ib].atom]));
  }
  if (w != nullptr) {
    work.download(staging.data(),d.dtw,packed*sizeof(double));
    w->assign(offsets.size(),std::vector<double>());
    for (std::size_t x = 0; x < offsets.size(); ++x) {
      if (offsets[x] == absent) continue;
      const auto* from = staging.data()+offsets[x];
      (*w)[x].assign(from,from+(d.t_offset[x+1]-d.t_offset[x]));
    }
  }
}

// A rank only needs T for its centre atoms and the V neighbours of those
// centres. Leave the other entries empty in the packed T and dT arrays.
struct DeviceCallShape {
  DeviceSizes work;
  std::vector<std::size_t> t_size;
  std::size_t t_total = 0;
};

template <class Form>
DeviceCallShape device_call_shape(std::size_t atoms, const std::vector<CentrePart>& parts, Form& form)
{
  DeviceCallShape shape;
  std::vector<unsigned char> used(atoms);
  for (const CentrePart& part : parts)
    shape.work.widen(form.sizes(part.atom,part.last-part.first,used));
  shape.t_size.resize(atoms);
  for (std::size_t x = 0; x < atoms; ++x) {
    if (used[x] == 0) continue;
    shape.t_size[x] = form.t_size(x);
    shape.t_total += shape.t_size[x];
  }
  return shape;
}

template <class Form>
void upload_t_blocks(const DeviceCallShape& shape, Form& form, const DeviceArrays& d, DeviceWork& work)
{
  for (std::size_t x = 0; x < shape.t_size.size(); ++x) {
    if (shape.t_size[x] != 0)
      work.upload(d.t+d.t_offset[x],form.t(x),shape.t_size[x]*sizeof(double));
  }
}

// The parts of the centre atoms on the device; false when the device does
// not take them or stops.  Form gives the sizes and the plan of a centre and
// the T blocks of an atom.  k is written at the end only.
template <class Form>
bool device_range(const System& system, const std::vector<CentrePart>& parts, double factor,
                  std::span<const double> density, std::span<double> k, const OpenMXExxDevice& device,
                  double minimum_work, Form& form)
{
  if (device.accept == nullptr || device.allocate == nullptr || device.release == nullptr ||
      device.upload == nullptr || device.download == nullptr || device.dgemm == nullptr || device.move == nullptr ||
      device.finish == nullptr || parts.empty())
    return false;
  const DeviceCallShape shape = device_call_shape(system.orbital_count.size(),parts,form);
  // Only the V block and the two index panels are double buffered. The
  // large product scratch and the K accumulator stay on the compute queue.
  // Bound extra storage per rank, even for a pathological centre.
  auto allocated = shape.work;
  const bool pair = parts.size()>1 && allocated.v<=524288 && allocated.list<=262144 &&
                    allocated.length<=524288; // at most 8 MiB
  if (pair) {
    allocated.v *= 2;
    allocated.list *= 2;
    allocated.length *= 2;
  }
  if (shape.work.largest_product < minimum_work ||
      device.accept(device.context,device_multiplications(shape.work,DeviceUse::build),
                   DeviceArrays::bytes(allocated,k.size(),shape.t_total)) != 1)
    return false;

  const auto result = std::make_unique_for_overwrite<double[]>(k.size());
  const double nothing = 0.0;
  try {
    DeviceWork work(device);
    DeviceArrays d(work,allocated,k.size(),shape.t_size);
    d.capacity = shape.work;
    auto* const v = d.v;
    auto* const list = d.list;
    auto* const length = d.length;
    work.upload(d.density,density.data(),density.size()*sizeof(double));
    work.upload(d.k,k.data(),k.size()*sizeof(double));
    upload_t_blocks(shape,form,d,work);
    work.upload(d.zero,&nothing,sizeof(double));
    for (std::size_t i = 0; i < parts.size(); ++i) {
      const auto& part = parts[i];
      const bool second = pair && i%2;
      d.v = second ? v+shape.work.v : v;
      d.list = second ? list+shape.work.list : list;
      d.length = second ? length+shape.work.length : length;
      device_centre(system,part,factor,form.plan(part.atom),d,work);
      if (!pair || second || i+1 == parts.size()) work.finish();
      else std::swap(work.centre_upload,work.spare_upload);
    }
    work.download(result.get(),d.k,k.size()*sizeof(double));
  } catch (const DeviceStop&) {
    return false;
  }
  std::copy_n(result.get(),k.size(),k.begin());
  return true;
}

// The derivatives of the parts of the centre atoms on the device, part after
// part: visit(part, gradient) gets those of a part as soon as they are back
// on the host, in the layout of CentreGradient (Form::gradient()).  Returns
// the number of parts visited: all of them, or fewer when the device does
// not take the work or stops; the parts after them are left to the caller.
// With half the half form, whose form plans the groups of the half build.
template <class Form, class Visit>
std::size_t device_gradient_range(const System& system, const std::vector<CentrePart>& parts, double factor,
                                  std::span<const double> density, const OpenMXExxDevice& device,
                                  double minimum_work, Form& form,
                                  const Visit& visit, bool half = false)
{
  if (device.accept == nullptr || device.allocate == nullptr || device.release == nullptr ||
      device.upload == nullptr || device.download == nullptr || device.dgemm == nullptr || device.move == nullptr ||
      device.finish == nullptr || parts.empty())
    return 0;
  const DeviceCallShape shape = device_call_shape(system.orbital_count.size(),parts,form);
  const DeviceUse use = half ? DeviceUse::half_derivatives : DeviceUse::derivatives;
  if (shape.work.largest_product < minimum_work ||
      device.accept(device.context,device_multiplications(shape.work,use),
                   DeviceArrays::bytes(shape.work,density.size(),shape.t_total,use)) != 1)
    return 0;

  std::size_t done = 0;
  const double nothing = 0.0;
  try {
    DeviceWork work(device);
    DeviceArrays d(work,shape.work,density.size(),shape.t_size,use);
    work.upload(d.density,density.data(),density.size()*sizeof(double));
    upload_t_blocks(shape,form,d,work);
    work.upload(d.zero,&nothing,sizeof(double));
    std::vector<double> dt, staging;
    std::vector<std::vector<double>> dv, w;
    for (const CentrePart& part : parts) {
      device_derivatives(system,part,factor,form.plan(part.atom),d,work,staging,dt,dv,half ? &w : nullptr);
      visit(part,form.gradient(part,dt,dv,half ? &w : nullptr));
      ++done;
    }
  } catch (const DeviceStop&) {
  }
  return done;
}

// The site form in one array for the device, for the half build with half.
class DeviceBlocks {
 public:
  DeviceBlocks(const System& system, const BlockLayout& layout, double factor, bool half = false)
      : system_(system), factor_(factor), half_(half), store_(layout,std::span<double>())
  {
  }

  // The sizes of np ABFs of centre a.
  DeviceSizes sizes(std::size_t a, std::size_t np, std::span<unsigned char> used)
  {
    const SiteSink<LayoutBlocks> sink(system_,a,factor_,store_,half_);
    used[a] = 1;
    std::vector<std::array<std::size_t,4>> groups;
    for (std::size_t g = 0; g < sink.groups(); ++g) {
      const std::size_t atom = sink.atom(g), lb = system_.c_offset[atom].back();
      used[atom] = 1;
      groups.push_back({atom,lb,system_.c_neighbours[atom].size(),sink.folds_columns() ? 2*lb : 0});
    }
    const std::size_t ell = system_.c_offset[a].back();
    return device_sizes(system_,a,np,sink.size(),ell,groups,ell*sink.site_count(),true);
  }

  std::size_t t_size(std::size_t x) const { return system_.t[x].size(); }
  const double* t(std::size_t x) const { return system_.t[x].data(); }

  DeviceCentre plan(std::size_t a)
  {
    sink_.emplace(system_,a,factor_,store_,half_);     // half the V block of the centre lives in it
    SiteSink<LayoutBlocks>& sink = *sink_;
    DeviceCentre c;
    c.s = sink.size();
    c.missing_density_blocks = sink.device_rows(c.local,c.stored,c.length,c.begin);
    for (const int length : c.length) c.longest = std::max(c.longest,static_cast<std::size_t>(length));
    std::vector<std::size_t> seen(sink.folds_columns() ? c.s : 0);
    for (std::size_t ib = 0; ib < sink.groups(); ++ib) {
      DeviceGroup group;
      group.atom = sink.atom(ib);
      group.v = sink.v(ib);
      group.v_scale = sink.v_scale(ib);
      const GroupColumns& columns = sink.columns(ib);
      for (const std::size_t column : columns.column) group.column.push_back(static_cast<long long>(column));
      if (sink.folds_columns()) group.moved = column_moves(columns,seen);
      group.sign = !columns.negative.empty() && columns.negative[0] != 0 ? -1.0 : 1.0;
      group.first = sink.device_first(ib);
      group.first_stride = static_cast<long long>(system_.orbital_count[group.atom]);
      sink.device_second(ib,group.second_stored,group.second_local,group.second_length);
      for (const int length : group.second_length)
        group.second_longest = std::max(group.second_longest,static_cast<std::size_t>(length));
      c.groups.push_back(std::move(group));
    }
    return c;
  }

  // The derivatives of a part from those of the device: dt and w have the
  // columns of System::t, and the groups are the V neighbours, or those of
  // the half build with w (the half form).
  CentreGradient gradient(const CentrePart& part, std::vector<double>& dt, std::vector<std::vector<double>>& dv,
                          std::vector<std::vector<double>>* w) const
  {
    CentreGradient gradient{std::move(dt),{},{}};
    if (w != nullptr) gradient.w = std::move(*w);
    gradient.v.resize(system_.v_neighbours[part.atom].size());
    for (std::size_t ib = 0; ib < dv.size(); ++ib) gradient.v[sink_->neighbour_index(ib)] = std::move(dv[ib]);
    return gradient;
  }

 private:
  const System& system_;
  double factor_;
  bool half_;
  LayoutBlocks store_;                     // the layout, for the offsets of the blocks; nothing is written to it
  std::optional<SiteSink<LayoutBlocks>> sink_;   // the sink of the centre of the last plan
};

// The Gamma form for the device, for the half build with half.  The T blocks
// are folded as GammaSink folds them; folding depends on the atom only.
class DeviceGamma {
 public:
  DeviceGamma(const System& system, double factor, const std::vector<std::size_t>& offset, bool half = false)
      : system_(system), factor_(factor), half_(half), offset_(offset),
        folding_(system,0,factor,std::span<double>(),offset)
  {
  }

  // The sizes of np ABFs of centre a.
  DeviceSizes sizes(std::size_t a, std::size_t np, std::span<unsigned char> used)
  {
    GammaSink sink(system_,a,factor_,std::span<double>(),offset_,half_);
    used[a] = 1;
    std::vector<std::array<std::size_t,4>> groups;
    for (std::size_t g = 0; g < sink.groups(); ++g) {
      const std::size_t atom = sink.atom(g);
      used[atom] = 1;
      groups.push_back({atom,sink.width(atom),0,0});
    }
    return device_sizes(system_,a,np,offset_.back(),sink.width(a),groups,0,false);
  }

  std::size_t t_size(std::size_t x)
  {
    return system_.abf_count[x]*system_.orbital_count[x]*folding_.width(x);
  }
  const double* t(std::size_t x) { return folding_.t(x); }

  DeviceCentre plan(std::size_t a)
  {
    sink_.emplace(system_,a,factor_,std::span<double>(),offset_,half_);  // the V blocks of the groups live in it
    GammaSink& sink = *sink_;
    const std::size_t n = offset_.back();
    DeviceCentre c;
    c.s = n;
    for (const std::size_t r : sink.rows()) c.row.push_back(static_cast<long long>(r*n));
    for (std::size_t g = 0; g < sink.groups(); ++g) {
      DeviceGroup group;
      group.atom = sink.atom(g);
      group.v = sink.v(g);
      group.v_scale = sink.v_scale(g);
      for (const std::size_t column : sink.columns(g).column) group.column.push_back(static_cast<long long>(column));
      group.first = static_cast<long long>(offset_[a]*n+offset_[group.atom]);
      group.first_stride = static_cast<long long>(n);
      group.second = static_cast<long long>(offset_[a]*n);
      group.second_stride = static_cast<long long>(n);
      c.groups.push_back(std::move(group));
    }
    return c;
  }

  // The derivatives of a part from those of the device in the folded
  // arrays, with the sink of the plan of the part; w in the half form.
  CentreGradient gradient(const CentrePart& part, std::vector<double>& dt, std::vector<std::vector<double>>& dv,
                          std::vector<std::vector<double>>* w)
  {
    return unfolded_gradient(system_,part.atom,part.first,part.last,*sink_,offset_,dt,dv,w);
  }

 private:
  const System& system_;
  double factor_;
  bool half_;
  const std::vector<std::size_t>& offset_;
  GammaSink folding_;                      // the folded T blocks of all atoms
  std::optional<GammaSink> sink_;          // the sink of the centre of the last plan
};

} // namespace

// ---- site form -------------------------------------------------------------

BlockMatrix::BlockMatrix(std::vector<std::size_t> orbital_count) : orbital_count_(std::move(orbital_count)) {}

std::span<double> BlockMatrix::at(const BlockKey& key)
{
  const std::size_t atoms = orbital_count_.size();
  if (key.row < 0 || key.column < 0 || static_cast<std::size_t>(key.row) >= atoms ||
      static_cast<std::size_t>(key.column) >= atoms)
    throw std::out_of_range("an atom of a block does not exist");
  const auto found = blocks_.find(key);
  if (found != blocks_.end()) return found->second;
  const std::size_t size = orbital_count_[static_cast<std::size_t>(key.row)]*orbital_count_[static_cast<std::size_t>(key.column)];
  return blocks_.emplace(key,std::vector<double>(size,0.0)).first->second;
}

std::span<const double> BlockMatrix::find(const BlockKey& key) const noexcept
{
  const auto found = blocks_.find(key);
  return found != blocks_.end() ? std::span<const double>(found->second) : std::span<const double>();
}

void BlockMatrix::scale(double factor) noexcept
{
  for (auto& [key, block] : blocks_)
    for (double& value : block) value *= factor;
}

void add_exchange_blocks(const System& system, std::size_t atom, double factor, const DensityBlocks& density,
                         BlockMatrix& k, const DenseBackend& backend)
{
  check(system);
  if (atom >= system.orbital_count.size()) throw std::out_of_range("the centre atom does not exist");
  if (!density) throw std::invalid_argument("the exchange matrix needs a density matrix");
  if (!std::ranges::equal(k.orbital_count(),system.orbital_count))
    throw std::invalid_argument("the blocks of K do not belong to this system");
  SiteSink<BlockMatrix> sink(system,atom,factor,k);
  centre_contribution(system,atom,0,system.abf_count[atom],sink.size(),sink.density(density).data(),sink,backend);
}

BlockMatrix exchange_blocks(const System& system, const DensityBlocks& density, double alpha,
                            const DenseBackend& backend)
{
  BlockMatrix k(system.orbital_count);
  for (std::size_t a = 0; a < system.orbital_count.size(); ++a) add_exchange_blocks(system,a,-alpha,density,k,backend);
  return k;
}

double exchange_energy(const DensityBlocks& density, const BlockMatrix& k)
{
  if (!density) throw std::invalid_argument("the exchange energy needs a density matrix");
  double total = 0.0;
  std::vector<double> block;
  for (const auto& [key, values] : k.blocks()) {
    block.assign(values.size(),0.0);
    density(key,block);
    for (std::size_t e = 0; e < values.size(); ++e) total += block[e]*values[e];
  }
  return 0.5*total;
}

double exchange_change(const DensityBlocks& density, const BlockMatrix& k, const BlockMatrix& k_previous)
{
  if (!density) throw std::invalid_argument("the change of the exchange matrix needs a density matrix");
  if (!std::ranges::equal(k.orbital_count(),k_previous.orbital_count()))
    throw std::invalid_argument("the two exchange matrices belong to different systems");
  double total = 0.0;
  std::vector<double> block;
  for (const auto& [key, values] : k.blocks()) {
    const std::span<const double> previous = k_previous.find(key);
    block.assign(values.size(),0.0);
    density(key,block);
    for (std::size_t e = 0; e < values.size(); ++e) total += block[e]*(values[e]-(previous.empty() ? 0.0 : previous[e]));
  }
  for (const auto& [key, values] : k_previous.blocks()) {
    if (!k.find(key).empty()) continue;
    block.assign(values.size(),0.0);
    density(key,block);
    for (std::size_t e = 0; e < values.size(); ++e) total -= block[e]*values[e];
  }
  return total;
}

// ---- site form in one array --------------------------------------------------

std::size_t BlockLayout::find(const BlockKey& key) const noexcept
{
  const auto found = std::lower_bound(keys.begin(),keys.end(),key);
  return found != keys.end() && *found == key ? static_cast<std::size_t>(found-keys.begin()) : keys.size();
}

BlockLayout exchange_layout(const System& system)
{
  check(system);
  const std::size_t atoms = system.orbital_count.size();

  // S(A) of every centre atom, and the range of the cells of its sites.
  struct Columns {
    std::vector<Site> sites;
    std::array<int,3> low{}, high{};
  };
  std::vector<Columns> columns(atoms);
  for (std::size_t a = 0; a < atoms; ++a) {
    Columns& s = columns[a];
    s.sites = column_sites(system,a);                 // begins with A itself, in the cell at the origin
    for (const Site& site : s.sites)
      for (std::size_t x = 0; x < 3; ++x) {
        s.low[x] = std::min(s.low[x],site.cell[x]);
        s.high[x] = std::max(s.high[x],site.cell[x]);
      }
  }

  // The rows of the blocks of a centre atom are its C neighbours.  For every
  // atom x: the centres that have an image of x as a row site, with the cell
  // of that image.
  struct Row {
    std::size_t centre;
    std::array<int,3> cell;
  };
  std::vector<std::vector<Row>> rows(atoms);
  for (std::size_t a = 0; a < atoms; ++a)
    for (const Site& site : system.c_neighbours[a]) rows[static_cast<std::size_t>(site.atom)].push_back({a,site.cell});

  // The keys of row atom x are (x, y, R_y - R_x) for the row sites (x, R_x)
  // and the column sites (y, R_y) of one centre.  They are marked in a table
  // over y and the cells in range and read off in the order of the keys.
  BlockLayout layout;
  layout.offset.push_back(0);
  std::vector<unsigned char> seen;
  for (std::size_t x = 0; x < atoms; ++x) {
    std::array<int,3> low{}, high{};                  // the row site (x, 0) of centre x gives the cell 0
    for (const Row& row : rows[x])
      for (std::size_t i = 0; i < 3; ++i) {
        low[i] = std::min(low[i],columns[row.centre].low[i]-row.cell[i]);
        high[i] = std::max(high[i],columns[row.centre].high[i]-row.cell[i]);
      }
    std::array<std::size_t,3> extent{};
    for (std::size_t i = 0; i < 3; ++i) extent[i] = static_cast<std::size_t>(high[i]-low[i])+1;
    seen.assign(atoms*extent[0]*extent[1]*extent[2],0);
    for (const Row& row : rows[x])
      for (const Site& site : columns[row.centre].sites) {
        std::size_t index = static_cast<std::size_t>(site.atom);
        for (std::size_t i = 0; i < 3; ++i)
          index = index*extent[i]+static_cast<std::size_t>(site.cell[i]-row.cell[i]-low[i]);
        seen[index] = 1;
      }
    std::size_t index = 0;
    for (std::size_t y = 0; y < atoms; ++y) {
      const std::size_t size = system.orbital_count[x]*system.orbital_count[y];
      for (int c0 = low[0]; c0 <= high[0]; ++c0)
        for (int c1 = low[1]; c1 <= high[1]; ++c1)
          for (int c2 = low[2]; c2 <= high[2]; ++c2, ++index) {
            if (!seen[index]) continue;
            layout.keys.push_back(BlockKey{static_cast<int>(x),static_cast<int>(y),{c0,c1,c2}});
            layout.offset.push_back(layout.offset.back()+size);
          }
    }
  }
  return layout;
}

BlockLayout projected_exchange_layout(const System& system, std::vector<BlockKey> keys)
{
  check(system);
  if (keys.empty() || system.folding.period[0] != 0)
    throw std::invalid_argument("the projected layout needs unfolded block keys");
  const auto atoms = static_cast<int>(system.orbital_count.size());
  std::sort(keys.begin(),keys.end());
  if (std::adjacent_find(keys.begin(),keys.end()) != keys.end())
    throw std::invalid_argument("duplicate projected block key");
  BlockLayout layout;
  layout.keys = std::move(keys);
  layout.offset.reserve(layout.keys.size()+1);
  layout.offset.push_back(0);
  const auto contains = [&](const BlockKey& key) { return layout.find(key) < layout.keys.size(); };
  for (const BlockKey& key : layout.keys) {
    if (key.row < 0 || key.row >= atoms || key.column < 0 || key.column >= atoms ||
        std::ranges::find(key.cell,std::numeric_limits<int>::min()) != key.cell.end())
      throw std::invalid_argument("invalid projected block key");
    if (!contains({key.column,key.row,{-key.cell[0],-key.cell[1],-key.cell[2]}}))
      throw std::invalid_argument("the projected layout lacks the mirror image of a block");
    const std::size_t elements = system.orbital_count[key.row]*system.orbital_count[key.column];
    if (elements > std::numeric_limits<std::size_t>::max()-layout.offset.back())
      throw std::length_error("the projected block layout is too large");
    layout.offset.push_back(layout.offset.back()+elements);
  }
  layout.active_v_neighbours.resize(atoms);
  for (int a = 0; a < atoms; ++a) {
    const auto& neighbours = system.v_neighbours[a];
    auto& active = layout.active_v_neighbours[a];
    active.push_back(0);  // the onsite group keeps the local column layout nonempty
    for (std::size_t i = 1; i < neighbours.size(); ++i) {
      const Site& b = neighbours[i];
      // Each energy term of V(A,B) contains D[A,B], or a product of
      // D[A,loc(B)] and D[loc(A),B]. The projected K and force weights
      // vanish if either of the latter two regions is structurally zero.
      const auto left = [&](const Site& p) { return contains({p.atom,b.atom,difference(b.cell,p.cell)}); };
      const auto right = [&](const Site& q) { return contains({a,q.atom,sum(b.cell,q.cell)}); };
      if (std::ranges::any_of(system.c_neighbours[a],left) && std::ranges::any_of(system.c_neighbours[b.atom],right))
        active.push_back(i);
    }
  }
  return layout;
}

namespace {

void check_arrays(const System& system, const BlockLayout& layout, std::span<const double> density,
                  std::span<const double> k)
{
  check(system);
  check(system,layout);
  if (density.size() != layout.elements()) throw std::invalid_argument("the density matrix does not have the size of the layout");
  if (k.size() != layout.elements()) throw std::invalid_argument("the exchange matrix does not have the size of the layout");
}

// The part of a centre atom on the host, for arrays that fit the system; the
// part of the half build with half.
void add_blocks_part(const System& system, const BlockLayout& layout, const CentrePart& part, double factor,
                     std::span<const double> density, std::span<double> k, const DenseBackend& backend,
                     bool half = false)
{
  LayoutBlocks store(layout,k);
  SiteSink<LayoutBlocks> sink(system,part.atom,factor,store,half);
  const std::unique_ptr<double[]> dloc = sink.density(density,backend,piece_count(part.last-part.first,backend));
  centre_contribution(system,part.atom,part.first,part.last,sink.size(),dloc.get(),sink,backend);
}

// add_exchange_blocks_abfs(), and the half build with half.
bool blocks_abfs(const System& system, const BlockLayout& layout, std::size_t first, std::size_t last, double factor,
                 std::span<const double> density, std::span<double> k, const DenseBackend& backend, bool half)
{
  check(system);
  const std::vector<std::size_t> offset = abf_offsets(system);
  if (first > last || last > offset.back()) throw std::out_of_range("the range of ABFs is not inside the unit cell");
  if (first == last) return false;
  check_arrays(system,layout,density,k);
  const std::vector<CentrePart> parts = centre_parts(offset,first,last);
  if (const OpenMXExxDevice* device = backend.device(); device != nullptr) {
    DeviceBlocks form(system,layout,factor,half);
    if (device_range(system,parts,factor,density,k,*device,backend.minimum_device_work(),form)) return true;
  }
  for (const CentrePart& part : parts) add_blocks_part(system,layout,part,factor,density,k,backend,half);
  return false;
}

} // namespace

void add_exchange_blocks(const System& system, const BlockLayout& layout, std::size_t atom, double factor,
                         std::span<const double> density, std::span<double> k, const DenseBackend& backend)
{
  check(system);
  if (atom >= system.orbital_count.size()) throw std::out_of_range("the centre atom does not exist");
  check_arrays(system,layout,density,k);
  add_blocks_part(system,layout,CentrePart{atom,0,system.abf_count[atom]},factor,density,k,backend);
}

bool add_exchange_blocks_abfs(const System& system, const BlockLayout& layout, std::size_t first, std::size_t last,
                              double factor, std::span<const double> density, std::span<double> k,
                              const DenseBackend& backend)
{
  return blocks_abfs(system,layout,first,last,factor,density,k,backend,false);
}

bool add_exchange_blocks_half_abfs(const System& system, const BlockLayout& layout, std::size_t first,
                                   std::size_t last, double factor, std::span<const double> density,
                                   std::span<double> k, const DenseBackend& backend)
{
  return blocks_abfs(system,layout,first,last,factor,density,k,backend,true);
}

bool add_exchange_blocks_range(const System& system, const BlockLayout& layout, std::size_t first, std::size_t last,
                               double factor, std::span<const double> density, std::span<double> k,
                               const DenseBackend& backend)
{
  if (first > last || last > system.orbital_count.size())
    throw std::out_of_range("the range of centre atoms is not inside the unit cell");
  if (first == last) return false;
  check(system);
  const std::vector<std::size_t> offset = abf_offsets(system);
  return add_exchange_blocks_abfs(system,layout,offset[first],offset[last],factor,density,k,backend);
}

// ---- the work of a build ------------------------------------------------------

namespace {

// The time of the operations of a build relative to one multiplication of
// the products with the T blocks of the centre (G and the last product),
// with OpenBLAS on one thread: silicon with HSE06 and PBE0 and diamond with
// HSE06, the time of every product of the build (section 12 of the guide).
constexpr double v_product_time = 1.4;    // a multiplication of W = V T
constexpr double term_time = 3.6;         // a multiplication of the four terms of one ABF and V neighbour
constexpr double moved_time = 500.0;      // an element of G: its transposition, and the bracket set to zero and turned
constexpr double read_time = 16.0;        // an element of the T blocks that the product W = V T of a part reads
constexpr double array_time = 290.0;      // an element of D[loc(A), .] and of the last result, gathered and added

} // namespace

BuildCosts build_costs(const System& system, bool sites, bool half, const BlockLayout* layout)
{
  check(system);
  const std::size_t atoms = system.orbital_count.size(), n = orbital_total(system);
  const auto product = [](std::size_t a, std::size_t b, std::size_t c) {
    return static_cast<double>(a)*static_cast<double>(b)*static_cast<double>(c);
  };
  // The columns of the T blocks of every atom: the orbitals of its C
  // neighbours, and in the Gamma form those of the atoms among them.
  std::vector<std::size_t> width(atoms);
  std::vector<unsigned char> seen;
  for (std::size_t a = 0; a < atoms; ++a) {
    width[a] = system.c_offset[a].back();
    if (sites) continue;
    seen.assign(atoms,0);
    width[a] = 0;
    for (const Site& site : system.c_neighbours[a]) {
      const std::size_t c = static_cast<std::size_t>(site.atom);
      if (!seen[c]) width[a] += system.orbital_count[c];
      seen[c] = 1;
    }
  }
  BuildCosts cost{std::vector<double>(atoms),std::vector<double>(atoms),std::vector<double>(atoms)};
  for (std::size_t a = 0; a < atoms; ++a) {
    const std::size_t ua = system.orbital_count[a];
    // The V neighbours of the build; the half build of the Gamma form takes
    // the atoms b >= a below.
    const std::vector<std::size_t> groups = group_neighbours(system,a,sites && half,sites ? layout : nullptr);
    std::size_t s = n;                                 // the columns of D[loc(A), .]
    if (sites) {
      s = 0;
      for (const Site& site : folded_sites(system,column_sites(system,a,groups)).sites)
        s += system.orbital_count[static_cast<std::size_t>(site.atom)];
    }
    // G and the last product, and the four terms and W of every group: a V
    // neighbour in the site form, an atom among the V neighbours in the
    // Gamma form.
    double multiplications = 2.0*product(ua,s,width[a]);
    double time = multiplications+moved_time*product(ua,s,1);
    double part = array_time*product(width[a],s,1);
    seen.assign(atoms,0);
    for (const std::size_t i : groups) {
      const std::size_t b = static_cast<std::size_t>(system.v_neighbours[a][i].atom);
      if (!sites && (seen[b] || (half && b < a))) continue;
      seen[b] = 1;
      const std::size_t ub = system.orbital_count[b], nq = system.abf_count[b];
      multiplications += product(ub,width[b],nq+4*ua);
      time += v_product_time*product(ub,width[b],nq)+term_time*product(ub,width[b],4*ua);
      part += read_time*product(ub,width[b],nq);
    }
    cost.multiplications[a] = multiplications;
    cost.per_abf[a] = time;
    cost.per_part[a] = part;
  }
  return cost;
}

std::vector<std::size_t> divide_abfs(const System& system, bool sites, bool half, std::size_t processes,
                                     const BlockLayout* layout)
{
  if (processes == 0) throw std::invalid_argument("a division of the ABFs needs a process");
  const BuildCosts cost = build_costs(system,sites,half,layout);
  const std::size_t atoms = system.abf_count.size();
  // The fewest ranges whose estimates stay within the bound, by the greedy
  // division: a range takes the next ABF while its estimate stays within the
  // bound.  No division within the bound has fewer ranges, because the
  // estimate of a range grows when it gains an ABF at either end.  A range
  // takes its first ABF in any case.
  std::vector<std::size_t> boundaries;
  const auto divide = [&](double bound) {
    boundaries.assign(1,0);
    double load = 0.0;
    std::size_t abf = 0;
    for (std::size_t a = 0; a < atoms; ++a) {
      bool open = false;                                              // the range holds ABFs of atom a
      for (std::size_t p = 0; p < system.abf_count[a]; ++p, ++abf) {
        if (abf > boundaries.back() && bound < load+cost.per_abf[a]+(open ? 0.0 : cost.per_part[a])) {
          boundaries.push_back(abf);
          load = 0.0;
          open = false;
        }
        load = load+cost.per_abf[a]+(open ? 0.0 : cost.per_part[a]);
        open = true;
      }
    }
    boundaries.push_back(abf);
    return boundaries.size()-1;
  };
  // The smallest bound that the processes can keep, by bisection between a
  // bound that they cannot keep and one that they can: no process does less
  // than one ABF with its part, and the processes together do no less than
  // the whole build in one part for each atom.  The whole build is added up
  // in the order of the greedy division, so that one range keeps it.  Every
  // process computes the same numbers and gets the same division.
  double total = 0.0, single = 0.0;
  for (std::size_t a = 0; a < atoms; ++a) {
    for (std::size_t p = 0; p < system.abf_count[a]; ++p) total = total+cost.per_abf[a]+(p == 0 ? cost.per_part[a] : 0.0);
    if (system.abf_count[a] != 0) single = std::max(single,cost.per_abf[a]+cost.per_part[a]);
  }
  double lower = std::max(single,total/static_cast<double>(processes)), upper = total;
  if (divide(lower) > processes) {
    for (int step = 0; step < 200 && upper-lower > 1e-12*upper; ++step) {
      const double middle = 0.5*(lower+upper);
      if (divide(middle) > processes) lower = middle;
      else upper = middle;
    }
    if (divide(upper) > processes) throw std::logic_error("the ABFs do not fit into the ranges of the processes");
  }
  // The processes after the last range get empty ranges at the end.
  boundaries.resize(processes+1,boundaries.back());
  return boundaries;
}

void mirror_blocks(const System& system, const BlockLayout& layout, std::span<double> values)
{
  if (values.size() != layout.elements()) throw std::invalid_argument("the array does not have the size of the layout");
  for_mirrored(system,layout,[&](std::size_t e, std::size_t f) {
    const double sum = values[e]+values[f];
    values[e] = sum;
    values[f] = sum;
  });
  // The diagonals of the blocks that are their own mirror images, M_xx(0).
  for (std::size_t i = 0; i < layout.keys.size(); ++i) {
    const BlockKey& key = layout.keys[i];
    if (key.row != key.column || key.cell != std::array<int,3>{0,0,0}) continue;
    const std::size_t u = system.orbital_count[static_cast<std::size_t>(key.row)];
    for (std::size_t r = 0; r < u; ++r) values[layout.offset[i]+r*u+r] *= 2.0;
  }
}

double block_asymmetry(const System& system, const BlockLayout& layout, std::span<const double> values)
{
  if (values.size() != layout.elements()) throw std::invalid_argument("the array does not have the size of the layout");
  double largest = 0.0;
  for_mirrored(system,layout,[&](std::size_t e, std::size_t f) {
    largest = std::max(largest,std::fabs(values[e]-values[f]));
  });
  return largest;
}

void symmetrize_blocks(const System& system, const BlockLayout& layout, std::span<double> values)
{
  (void)symmetrize_and_measure(system,layout,values);
}

double symmetrize_and_measure(const System& system, const BlockLayout& layout, std::span<double> values)
{
  if (values.size() != layout.elements()) throw std::invalid_argument("the array does not have the size of the layout");
  double largest = 0.0;
  for_mirrored(system,layout,[&](std::size_t e, std::size_t f) {
    largest = std::max(largest,std::fabs(values[e]-values[f]));
    const double mean = 0.5*(values[e]+values[f]);
    values[e] = mean;
    values[f] = mean;
  });
  return largest;
}

// ---- Gamma form ------------------------------------------------------------

std::size_t orbital_total(const System& system) noexcept
{
  std::size_t total = 0;
  for (const std::size_t u : system.orbital_count) total += u;
  return total;
}

namespace {

// The part of a centre atom on the host, for N x N arrays of the system; the
// part of the half build with half.
void add_gamma_part(const System& system, const std::vector<std::size_t>& offset, const CentrePart& part, double factor,
                    std::span<const double> density, std::span<double> k, const DenseBackend& backend,
                    bool half = false)
{
  const std::size_t n = offset.back();
  GammaSink sink(system,part.atom,factor,k,offset,half);
  const std::unique_ptr<double[]> dloc =
      gathered_rows(density,n,sink.rows(),backend,piece_count(part.last-part.first,backend));
  centre_contribution(system,part.atom,part.first,part.last,n,dloc.get(),sink,backend);
}

// add_exchange_gamma_abfs(), and the half build with half.
bool gamma_abfs(const System& system, std::size_t first, std::size_t last, double factor,
                std::span<const double> density, std::span<double> k, const DenseBackend& backend, bool half)
{
  check(system);
  const std::vector<std::size_t> abfs = abf_offsets(system);
  if (first > last || last > abfs.back()) throw std::out_of_range("the range of ABFs is not inside the unit cell");
  if (first == last) return false;
  const std::vector<std::size_t> offset = orbital_offsets(system);
  const std::size_t n = offset.back();
  check_dense(n,density.size(),"the density matrix is not N x N");
  check_dense(n,k.size(),"the exchange matrix is not N x N");
  const std::vector<CentrePart> parts = centre_parts(abfs,first,last);
  if (const OpenMXExxDevice* device = backend.device(); device != nullptr) {
    DeviceGamma form(system,factor,offset,half);
    if (device_range(system,parts,factor,density,k,*device,backend.minimum_device_work(),form)) return true;
  }
  for (const CentrePart& part : parts) add_gamma_part(system,offset,part,factor,density,k,backend,half);
  return false;
}

} // namespace

void add_exchange_gamma(const System& system, std::size_t atom, double factor, std::span<const double> density,
                        std::span<double> k, const DenseBackend& backend)
{
  check(system);
  if (atom >= system.orbital_count.size()) throw std::out_of_range("the centre atom does not exist");
  const std::vector<std::size_t> offset = orbital_offsets(system);
  const std::size_t n = offset.back();
  check_dense(n,density.size(),"the density matrix is not N x N");
  check_dense(n,k.size(),"the exchange matrix is not N x N");
  add_gamma_part(system,offset,CentrePart{atom,0,system.abf_count[atom]},factor,density,k,backend);
}

bool add_exchange_gamma_abfs(const System& system, std::size_t first, std::size_t last, double factor,
                             std::span<const double> density, std::span<double> k, const DenseBackend& backend)
{
  return gamma_abfs(system,first,last,factor,density,k,backend,false);
}

bool add_exchange_gamma_half_abfs(const System& system, std::size_t first, std::size_t last, double factor,
                                  std::span<const double> density, std::span<double> k, const DenseBackend& backend)
{
  return gamma_abfs(system,first,last,factor,density,k,backend,true);
}

// Keep both tiles of a transpose pair in cache. Each off-diagonal pair
// belongs to exactly one iteration, including in a partial last tile.
template<bool mean>
static double combine_gamma(const System& system, std::span<double> values)
{
  const std::size_t n = orbital_total(system);
  check_dense(n,values.size(),"the matrix is not N x N");
  constexpr std::size_t tile = 32;
  double largest = 0.0;
  for (std::size_t row = 0; row < n; row += tile) {
    const auto end = std::min(row+tile,n);
    if constexpr (!mean)
      for (auto i = row; i < end; ++i) values[i*n+i] *= 2.0;
    for (auto col = row; col < n; col += tile) {
      const auto last = std::min(col+tile,n);
      for (auto i = row; i < end; ++i)
        for (auto j = std::max(i+1,col); j < last; ++j) {
          const double a = values[i*n+j], b = values[j*n+i];
          if constexpr (mean) largest = std::max(largest,std::fabs(a-b));
          const double value = mean ? 0.5*(a+b) : a+b;
          values[i*n+j] = values[j*n+i] = value;
        }
    }
  }
  return largest;
}

double symmetrize_gamma(const System& system, std::span<double> values)
{
  return combine_gamma<true>(system,values);
}

void mirror_gamma(const System& system, std::span<double> values)
{
  (void)combine_gamma<false>(system,values);
}

bool add_exchange_gamma_range(const System& system, std::size_t first, std::size_t last, double factor,
                              std::span<const double> density, std::span<double> k, const DenseBackend& backend)
{
  if (first > last || last > system.orbital_count.size())
    throw std::out_of_range("the range of centre atoms is not inside the unit cell");
  if (first == last) return false;
  check(system);
  const std::vector<std::size_t> abfs = abf_offsets(system);
  return add_exchange_gamma_abfs(system,abfs[first],abfs[last],factor,density,k,backend);
}

std::vector<double> exchange_gamma(const System& system, std::span<const double> density, double alpha,
                                   const DenseBackend& backend)
{
  const std::size_t n = orbital_total(system);
  std::vector<double> k(n*n,0.0);
  add_exchange_gamma_range(system,0,system.orbital_count.size(),-alpha,density,k,backend);
  return k;
}

double exchange_energy_gamma(std::span<const double> density, std::span<const double> k)
{
  if (density.size() != k.size()) throw std::invalid_argument("the density and exchange matrices differ in size");
  double total = 0.0;
  for (std::size_t e = 0; e < k.size(); ++e) total += density[e]*k[e];
  return 0.5*total;
}

double exchange_change_gamma(std::span<const double> density, std::span<const double> k,
                             std::span<const double> k_previous)
{
  if (density.size() != k.size() || k.size() != k_previous.size())
    throw std::invalid_argument("the density and exchange matrices differ in size");
  double total = 0.0;
  for (std::size_t e = 0; e < k.size(); ++e) total += density[e]*(k[e]-k_previous[e]);
  return total;
}

ExchangeGradient exchange_gradient_gamma(const System& system, std::span<const double> density, double alpha,
                                         const DenseBackend& backend)
{
  check(system);
  const std::size_t atoms = system.orbital_count.size();
  const std::vector<std::size_t> offset = orbital_offsets(system);
  const std::size_t n = offset.back();
  check_dense(n,density.size(),"the density matrix is not N x N");
  std::vector<std::vector<std::size_t>> folded(atoms);
  for (std::size_t a = 0; a < atoms; ++a) folded[a] = folded_columns(system,offset,a);

  // G_P = T_P D[loc(A), .] for every atom, [(P,mu), column].
  std::vector<std::vector<double>> g(atoms);
  for (std::size_t a = 0; a < atoms; ++a) {
    const std::size_t rows = system.abf_count[a]*system.orbital_count[a];
    g[a].resize(rows*n);
    backend.multiply(rows,n,folded[a].size(),1.0,system.t[a].data(),gathered_rows(density,n,folded[a]).data(),0.0,
                     g[a].data());
  }

  ExchangeGradient gradient;
  gradient.t.resize(atoms);
  gradient.v.resize(atoms);
  std::vector<double> w, h1, h2, bracket, columns_of_density;
  for (std::size_t a = 0; a < atoms; ++a) {
    const std::size_t np = system.abf_count[a], ua = system.orbital_count[a], la = folded[a].size();
    const std::size_t rows = np*ua;
    const double* ta = system.t[a].data();
    bracket.assign(rows*n,0.0);                                        // R_P + R'_P of equation (16)
    gradient.v[a].resize(system.v_neighbours[a].size());
    for (std::size_t ib = 0; ib < system.v_neighbours[a].size(); ++ib) {
      const std::size_t b = static_cast<std::size_t>(system.v_neighbours[a][ib].atom);
      const std::size_t nq = system.abf_count[b], ub = system.orbital_count[b], lb = folded[b].size();
      const double* tb = system.t[b].data();
      const std::vector<std::size_t>& cb = folded[b];
      const std::vector<std::size_t>& ca = folded[a];

      w.resize(np*ub*lb);                                              // W [(P,nu), l]
      backend.multiply(np,ub*lb,nq,1.0,system.v[a][ib].data(),tb,0.0,w.data());
      for (std::size_t p = 0; p < np; ++p)
        for (std::size_t mu = 0; mu < ua; ++mu) {
          const double* row = density.data()+(offset[a]+mu)*n;         // D[A, .]
          double* target = bracket.data()+(p*ua+mu)*n;
          for (std::size_t nu = 0; nu < ub; ++nu) {
            const double* source = w.data()+(p*ub+nu)*lb;
            const double d = row[offset[b]+nu];
            double sum = 0.0;
            for (std::size_t l = 0; l < lb; ++l) {
              target[cb[l]] += d*source[l];                            // R_P[., loc(B)] += D[A,B] W_P
              sum += row[cb[l]]*source[l];
            }
            target[offset[b]+nu] += sum;                               // R'_P[., B] += D[A,loc(B)] W_P^T
          }
        }

      // Gamma_PQ = Tr[D C^P D C^Q], three sums.
      // H1 [P, j, l] = sum_i D[B_j, A_i] G_P[i, loc(B)_l]
      h1.assign(np*ub*lb,0.0);
      for (std::size_t p = 0; p < np; ++p)
        for (std::size_t j = 0; j < ub; ++j)
          for (std::size_t i = 0; i < ua; ++i) {
            const double d = density[(offset[b]+j)*n+offset[a]+i];
            const double* source = g[a].data()+(p*ua+i)*n;
            double* target = h1.data()+(p*ub+j)*lb;
            for (std::size_t l = 0; l < lb; ++l) target[l] += d*source[cb[l]];
          }
      // H2 [Q, i, l] = sum_j D[A_i, B_j] G_Q[j, loc(A)_l]
      h2.assign(nq*ua*la,0.0);
      for (std::size_t q = 0; q < nq; ++q)
        for (std::size_t i = 0; i < ua; ++i)
          for (std::size_t j = 0; j < ub; ++j) {
            const double d = density[(offset[a]+i)*n+offset[b]+j];
            const double* source = g[b].data()+(q*ub+j)*n;
            double* target = h2.data()+(q*ua+i)*la;
            for (std::size_t l = 0; l < la; ++l) target[l] += d*source[ca[l]];
          }
      std::vector<double>& dv = gradient.v[a][ib];
      dv.assign(np*nq,0.0);
      for (std::size_t p = 0; p < np; ++p)
        for (std::size_t q = 0; q < nq; ++q) {
          double sum = 0.0;
          for (std::size_t e = 0; e < ub*lb; ++e) sum += tb[q*ub*lb+e]*h1[p*ub*lb+e];
          for (std::size_t e = 0; e < ua*la; ++e) sum += ta[p*ua*la+e]*h2[q*ua*la+e];
          for (std::size_t i = 0; i < ua; ++i)
            for (std::size_t j = 0; j < ub; ++j)
              sum += 2.0*g[a][(p*ua+i)*n+offset[b]+j]*g[b][(q*ub+j)*n+offset[a]+i];
          dv[p*nq+q] = -0.5*alpha*sum;
        }
    }

    // F^P = (R_P + R'_P) D[., loc(A)], and dE/dT = -2 alpha F^P.
    columns_of_density.resize(n*la);
    for (std::size_t row = 0; row < n; ++row)
      for (std::size_t l = 0; l < la; ++l) columns_of_density[row*la+l] = density[row*n+folded[a][l]];
    gradient.t[a].assign(rows*la,0.0);
    backend.multiply(rows,la,n,-2.0*alpha,bracket.data(),columns_of_density.data(),0.0,gradient.t[a].data());
  }
  return gradient;
}

CentreGradient centre_gradient_blocks(const System& system, const BlockLayout& layout, std::size_t atom, double factor,
                                      std::span<const double> density, const DenseBackend& backend)
{
  check(system);
  if (atom >= system.orbital_count.size()) throw std::out_of_range("the centre atom does not exist");
  return centre_gradient_blocks(system,layout,atom,0,system.abf_count[atom],factor,density,backend);
}

CentreGradient centre_gradient_blocks(const System& system, const BlockLayout& layout, std::size_t atom,
                                      std::size_t first, std::size_t last, double factor,
                                      std::span<const double> density, const DenseBackend& backend)
{
  check(system);
  if (atom >= system.orbital_count.size()) throw std::out_of_range("the centre atom does not exist");
  if (first > last || last > system.abf_count[atom])
    throw std::out_of_range("the range of ABFs is not inside the centre atom");
  check(system,layout);
  if (density.size() != layout.elements()) throw std::invalid_argument("the density matrix does not have the size of the layout");
  CentreGradient gradient;
  if (first == last) {
    gradient.v.resize(system.v_neighbours[atom].size());
    return gradient;
  }
  // The sink gives the blocks and the columns; nothing is written to K.
  LayoutBlocks store(layout,std::span<double>());
  SiteSink<LayoutBlocks> sink(system,atom,factor,store);
  const std::unique_ptr<double[]> dloc = sink.density(density,backend,piece_count(last-first,backend));
  std::vector<std::vector<double>> grouped_v;
  centre_derivatives(system,atom,first,last,sink.size(),dloc.get(),sink,factor,backend,gradient.t,grouped_v);
  gradient.v.resize(system.v_neighbours[atom].size());
  for (std::size_t g = 0; g < sink.groups(); ++g) gradient.v[sink.neighbour_index(g)] = std::move(grouped_v[g]);
  return gradient;
}

std::size_t device_gradients_blocks(const System& system, const BlockLayout& layout, std::size_t first,
                                    std::size_t last, double factor, std::span<const double> density,
                                    const DenseBackend& backend, const GradientVisit& visit, bool half)
{
  const OpenMXExxDevice* device = backend.device();
  if (device == nullptr) return 0;
  check(system);
  const std::vector<std::size_t> offset = abf_offsets(system);
  if (first > last || last > offset.back()) throw std::out_of_range("the range of ABFs is not inside the unit cell");
  check(system,layout);
  if (density.size() != layout.elements()) throw std::invalid_argument("the density matrix does not have the size of the layout");
  if (first == last) return 0;
  DeviceBlocks form(system,layout,factor,half);
  return device_gradient_range(system,centre_parts(offset,first,last),factor,density,*device,backend.minimum_device_work(),form,
                               [&visit](const CentrePart& part, CentreGradient&& gradient) {
                                 visit(part.atom,part.first,part.last,std::move(gradient));
                               },
                               half);
}

std::size_t device_gradients_gamma(const System& system, std::size_t first, std::size_t last, double factor,
                                   std::span<const double> density, const DenseBackend& backend,
                                   const GradientVisit& visit, bool half)
{
  const OpenMXExxDevice* device = backend.device();
  if (device == nullptr) return 0;
  check(system);
  const std::vector<std::size_t> abfs = abf_offsets(system);
  if (first > last || last > abfs.back()) throw std::out_of_range("the range of ABFs is not inside the unit cell");
  const std::vector<std::size_t> offset = orbital_offsets(system);
  check_dense(offset.back(),density.size(),"the density matrix is not N x N");
  if (first == last) return 0;
  DeviceGamma form(system,factor,offset,half);
  return device_gradient_range(system,centre_parts(abfs,first,last),factor,density,*device,backend.minimum_device_work(),form,
                               [&visit](const CentrePart& part, CentreGradient&& gradient) {
                                 visit(part.atom,part.first,part.last,std::move(gradient));
                               },
                               half);
}

CentreGradient centre_gradient_gamma(const System& system, std::size_t atom, double factor,
                                     std::span<const double> density, const DenseBackend& backend)
{
  check(system);
  if (atom >= system.orbital_count.size()) throw std::out_of_range("the centre atom does not exist");
  return centre_gradient_gamma(system,atom,0,system.abf_count[atom],factor,density,backend);
}

CentreGradient centre_gradient_gamma(const System& system, std::size_t atom, std::size_t first, std::size_t last,
                                     double factor, std::span<const double> density, const DenseBackend& backend)
{
  check(system);
  if (atom >= system.orbital_count.size()) throw std::out_of_range("the centre atom does not exist");
  if (first > last || last > system.abf_count[atom])
    throw std::out_of_range("the range of ABFs is not inside the centre atom");
  const std::vector<std::size_t> offset = orbital_offsets(system);
  const std::size_t n = offset.back();
  check_dense(n,density.size(),"the density matrix is not N x N");
  CentreGradient gradient;
  const std::vector<Site>& neighbours = system.v_neighbours[atom];
  if (first == last) {
    gradient.v.resize(neighbours.size());
    return gradient;
  }
  GammaSink sink(system,atom,factor,std::span<double>(),offset);
  std::vector<double> folded_t;
  std::vector<std::vector<double>> grouped_v;
  const std::unique_ptr<double[]> dloc = gathered_rows(density,n,sink.rows(),backend,piece_count(last-first,backend));
  centre_derivatives(system,atom,first,last,n,dloc.get(),sink,factor,backend,folded_t,grouped_v);
  return unfolded_gradient(system,atom,first,last,sink,offset,folded_t,grouped_v);
}

CentreGradient half_gradient_blocks(const System& system, const BlockLayout& layout, std::size_t atom,
                                    std::size_t first, std::size_t last, double factor,
                                    std::span<const double> density, const DenseBackend& backend)
{
  check(system);
  if (atom >= system.orbital_count.size()) throw std::out_of_range("the centre atom does not exist");
  if (first > last || last > system.abf_count[atom])
    throw std::out_of_range("the range of ABFs is not inside the centre atom");
  check(system,layout);
  if (density.size() != layout.elements()) throw std::invalid_argument("the density matrix does not have the size of the layout");
  CentreGradient gradient;
  gradient.v.resize(system.v_neighbours[atom].size());
  gradient.w.resize(system.orbital_count.size());
  if (first == last) return gradient;
  // The sink of the half build gives the blocks and the columns; nothing is
  // written to K.
  LayoutBlocks store(layout,std::span<double>());
  SiteSink<LayoutBlocks> sink(system,atom,factor,store,true);
  const std::unique_ptr<double[]> dloc = sink.density(density,backend,piece_count(last-first,backend));
  std::vector<std::vector<double>> grouped_v;
  centre_derivatives(system,atom,first,last,sink.size(),dloc.get(),sink,factor,backend,gradient.t,grouped_v,
                     &gradient.w);
  for (std::size_t g = 0; g < sink.groups(); ++g) gradient.v[sink.neighbour_index(g)] = std::move(grouped_v[g]);
  return gradient;
}

CentreGradient half_gradient_gamma(const System& system, std::size_t atom, std::size_t first, std::size_t last,
                                   double factor, std::span<const double> density, const DenseBackend& backend)
{
  check(system);
  if (atom >= system.orbital_count.size()) throw std::out_of_range("the centre atom does not exist");
  if (first > last || last > system.abf_count[atom])
    throw std::out_of_range("the range of ABFs is not inside the centre atom");
  const std::vector<std::size_t> offset = orbital_offsets(system);
  const std::size_t n = offset.back(), atoms = system.orbital_count.size();
  check_dense(n,density.size(),"the density matrix is not N x N");
  if (first == last) {
    CentreGradient gradient;
    gradient.v.resize(system.v_neighbours[atom].size());
    gradient.w.resize(atoms);
    return gradient;
  }
  GammaSink sink(system,atom,factor,std::span<double>(),offset,true);
  std::vector<double> folded_t;
  std::vector<std::vector<double>> grouped_v, folded_w(atoms);
  const std::unique_ptr<double[]> dloc = gathered_rows(density,n,sink.rows(),backend,piece_count(last-first,backend));
  centre_derivatives(system,atom,first,last,n,dloc.get(),sink,factor,backend,folded_t,grouped_v,&folded_w);
  return unfolded_gradient(system,atom,first,last,sink,offset,folded_t,grouped_v,&folded_w);
}

} // namespace openmx::exx
