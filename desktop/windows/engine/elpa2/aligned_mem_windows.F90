! SPDX-License-Identifier: LGPL-3.0-only
! Windows implementation of the ELPA aligned_mem module.
module aligned_mem
  use, intrinsic :: iso_c_binding
  implicit none
  private
  public :: posix_memalign, free
  interface
    function aligned_malloc(bytes, alignment) bind(C, name="_aligned_malloc") result(ptr)
      import :: c_size_t, c_ptr
      integer(c_size_t), value :: bytes, alignment
      type(c_ptr) :: ptr
    end function
    subroutine free(ptr) bind(C, name="_aligned_free")
      import :: c_ptr
      type(c_ptr), value :: ptr
    end subroutine
  end interface
contains
  function posix_memalign(ptr, alignment, bytes) result(status)
    type(c_ptr), intent(out) :: ptr
    integer(c_intptr_t), value :: alignment, bytes
    integer(c_int) :: status
    ptr = aligned_malloc(bytes, alignment)
    status = merge(0_c_int, 12_c_int, c_associated(ptr))
  end function
end module
