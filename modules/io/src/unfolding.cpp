#include <openmx/io/unfolding.hpp>

#include <climits>
#include <cstdio>
#include <utility>

// The order of the lookups, the defaults and the messages are those of the
// band unfolding part of Input_std() in OpenMX 4.0 (the Unfolding.* keywords
// by C.-C. Lee and the UnfoldBand.* path by M. Fukuda). The return values of
// the scans inside <Unfolding.ReferenceVectors, <Unfolding.Referenceorigin
// and <Unfolding.Map are ignored there as well; the closing tags catch most
// malformed blocks.
namespace openmx::io {

namespace {

void say(FILE* stream, const char* text)
{
  if (stream) std::fputs(text, stream);
}

}  // namespace

int read_unfolding(OpenMXKeywordFiles* files, const OpenMXIoUnfoldingCell& cell,
                   const OpenMXIoUnfoldingStreams& streams, UnfoldingInput& out)
{
  UnfoldingInput in;
  OpenMXIoUnfolding& s=in.settings;
  int errors=0;
  auto finish=[&](int status) {
    out=std::move(in);
    return status;
  };

  openmx_io_logical(files,"Unfolding.Electronic.Band",&s.enabled,0);
  if (s.enabled==1) {
    FILE* fp=openmx_io_find(files,"<Unfolding.ReferenceVectors");
    if (fp) {
      for (auto& row : s.reference_vectors) {
        if (std::fscanf(fp,"%lf %lf %lf",&row[0],&row[1],&row[2])!=3) {}
      }
      if (!openmx_io_last(files,"Unfolding.ReferenceVectors>")) {
        say(streams.messages,"Format error in Unfolding.ReferenceVectors\n");
        ++errors;
      }
      if (cell.angstrom) {
        for (auto& row : s.reference_vectors)
          for (double& value : row) value=value/OPENMX_IO_BOHR_RADIUS_ANGSTROM;
      }
    }
    else {
      for (int i=0;i<3;++i)
        for (int j=0;j<3;++j) s.reference_vectors[i][j]=cell.cell[i][j];
    }

    fp=openmx_io_find(files,"<Unfolding.Referenceorigin");
    if (fp) {
      if (std::fscanf(fp,"%lf %lf %lf",&s.origin[0],&s.origin[1],&s.origin[2])!=3) {}
      if (!openmx_io_last(files,"Unfolding.Referenceorigin>")) {
        say(streams.messages,"Format error in Unfolding.Referenceorigin\n");
        ++errors;
      }
      if (cell.angstrom) {
        for (double& value : s.origin) value=value/OPENMX_IO_BOHR_RADIUS_ANGSTROM;
      }
      s.origin_given=1;
    }
    else {
      // The unfolding replaces the marker by an origin of its own.
      s.origin[0]=-0.9999900023114;
      s.origin[1]=-0.9999900047614;
      s.origin[2]=-0.9999900058914;
    }

    openmx_io_double(files,"Unfolding.LowerBound",&s.lower_bound,-10.0);
    openmx_io_double(files,"Unfolding.UpperBound",&s.upper_bound,10.0);
    if (s.lower_bound>=s.upper_bound) {
      say(streams.messages,"Unfolding: Lower bound must be lower than the upper bound.\n");
      ++errors;
    }
    s.lower_bound=s.lower_bound/OPENMX_IO_HARTREE_EV;
    s.upper_bound=s.upper_bound/OPENMX_IO_HARTREE_EV;

    s.atom_count=cell.atom_count>0 ? cell.atom_count : 0;
    in.atom_map.assign(static_cast<std::size_t>(s.atom_count),0);
    fp=openmx_io_find(files,"<Unfolding.Map");
    if (fp) {
      int serial=0;
      for (int i=0;i<s.atom_count;++i) {
        if (std::fscanf(fp,"%i %i",&serial,&in.atom_map[i])!=2) {}
        if (serial!=i+1 || in.atom_map[i]<0) {
          say(streams.messages,"Format error in Unfolding.Map! (Values cannot be negative.)\n");
          ++errors;
        }
      }
      if (!openmx_io_last(files,"Unfolding.Map>")) {
        say(streams.messages,"Format error in Unfolding.Map\n");
        ++errors;
      }
    }
    else {
      for (int i=0;i<s.atom_count;++i) in.atom_map[i]=i;
    }

    if (cell.unsupported_solver) {
      if (streams.messages) {
        std::fprintf(streams.messages,
          "Unfolding.fileout=ON is not supported in case of scf.EigenvalueSolver=%s\n",
          cell.unsupported_solver);
      }
      say(streams.messages,"Unfolding.fileout is changed to OFF\n");
      s.enabled=0;
    }

    openmx_io_int(files,"Unfolding.Nkpoint",&s.kpoint_count,0);
    if (s.kpoint_count<0 || s.kpoint_count==INT_MAX) {
      say(streams.messages,"Invalid Unfolding.Nkpoint.\n");
      return finish(-1);
    }
    openmx_io_int(files,"Unfolding.desired_totalnkpt",&s.desired_kpoints,0);
    if (s.desired_kpoints<0) {
      say(streams.messages,"Unfolding.desired_totalnkpt must be positive.\n");
      ++errors;
    }

    in.kpoints.assign(static_cast<std::size_t>(s.kpoint_count),OpenMXIoUnfoldingKPoint{});
    fp=openmx_io_find(files,"<Unfolding.kpoint");
    if (fp) {
      for (int i=0;i<s.kpoint_count;++i) {
        auto& point=in.kpoints[i];
        if (std::fscanf(fp,"%499s %lf %lf %lf",point.label,&point.k[0],&point.k[1],&point.k[2])!=4)
          return finish(-1);
        if (streams.details) {
          std::fprintf(streams.details,"<Input_std>  Unfolding.kpoint %2d  %10.6f  %10.6f  %10.6f\n",
                       i,point.k[0],point.k[1],point.k[2]);
        }
      }
      if (!openmx_io_last(files,"Unfolding.kpoint>")) {
        say(streams.messages,"Format error for Unfolding.kpoint\n");
        ++errors;
      }
    }
  }

  // The path is read whether or not the unfolding is on.
  openmx_io_int(files,"UnfoldBand.Nkpath",&s.path_count,0);
  if (streams.details) std::fprintf(streams.details,"UnfoldBand.Nkpath=%d\n",s.path_count);
  if (s.path_count<0 || s.path_count==INT_MAX) return finish(-1);
  if (s.path_count>0) {
    in.path.assign(static_cast<std::size_t>(s.path_count),OpenMXIoUnfoldingSegment{});
    say(streams.path_details,"kpath\n");
    FILE* fp=openmx_io_find(files,"<UnfoldBand.kpath");
    if (fp) {
      for (auto& segment : in.path) {
        if (std::fscanf(fp,"%lf %lf %lf %lf %lf %lf %499s %499s",
                        &segment.k[0][0],&segment.k[0][1],&segment.k[0][2],
                        &segment.k[1][0],&segment.k[1][1],&segment.k[1][2],
                        segment.label[0],segment.label[1])!=8)
          return finish(-1);
        if (streams.path_details) {
          std::fprintf(streams.path_details,"(%lf %lf %lf) (%lf %lf %lf) %s %s\n",
                       segment.k[0][0],segment.k[0][1],segment.k[0][2],
                       segment.k[1][0],segment.k[1][1],segment.k[1][2],
                       segment.label[0],segment.label[1]);
        }
      }
      if (!openmx_io_last(files,"UnfoldBand.kpath>")) {
        say(streams.messages,"Format error near UnfoldBand.kpath>\n");
        ++errors;
      }
      s.path_given=1;
    }
    else {
      say(streams.messages,"<UnfoldBand.kpath is necessary.\n");
      ++errors;
    }
  }
  return finish(errors);
}

}  // namespace openmx::io
