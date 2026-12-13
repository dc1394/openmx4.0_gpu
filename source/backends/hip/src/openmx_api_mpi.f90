! Fortran 2008 interface for MPI installations built with --enable-mpi-fortran=usempi.
! The caller's integer communicator is already an MPI_Fint.
module openmx_api_f08
  use, intrinsic :: iso_c_binding, only: c_int, c_char, c_null_char
  implicit none
  private
  public :: openmx_run

  interface
    function run_c(comm, path, nt) bind(C, name="openmx_api_f") result(ierr)
      import :: c_int, c_char
      integer(c_int), value :: comm, nt
      character(kind=c_char), intent(in) :: path(*)
      integer(c_int) :: ierr
    end function run_c
  end interface

contains
  integer function openmx_run(comm, input_file, nt) result(ierr)
    integer, intent(in) :: comm, nt
    character(len=*), intent(in) :: input_file
    ierr = run_c(int(comm, c_int), trim(input_file)//c_null_char, int(nt, c_int))
  end function openmx_run
end module openmx_api_f08
