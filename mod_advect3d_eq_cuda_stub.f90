!-------------------------------------------------------------------------------
!> module advect3d_eq_cuda (stub)
!!
!! @par Description
!!      Placeholder for mod_advect3d_eq_cuda.cuf in builds without CUDA Fortran.
!!      It keeps the interface so that the CPU build links; selecting
!!      a CUDA Fortran kernel (TendencyKernel_Type other than "CPU") at run time
!!      stops with an error.
!<
module mod_advect3d_eq_cuda
  use mod_common, only: RP
  implicit none
  private

  public :: advect3d_eq_cuda_setup
  public :: advect3d_eq_cuda_fused_available
  public :: advect3d_eq_cuda_tensorcore_available
  public :: advect3d_eq_cuda_kernel_available
  public :: cal_elembnd_flux_cuda
  public :: cal_dqdt_cuda
  public :: cal_dqdt_oddeven_cuda
  public :: cal_dqdt_tensorcore_cuda
  public :: cal_dqdt_oddeven_tensorcore_cuda
  public :: cal_tend_fused_cuda
  public :: cal_tend_fused_oddeven_cuda
  public :: cal_tend_fused_tensorcore_cuda
  public :: cal_tend_fused_oddeven_tensorcore_cuda
  public :: copy_q_to_device
  public :: copy_dqdt_to_host
  public :: copy_ebnd_flux_to_host

contains
  subroutine advect3d_eq_cuda_setup( &
    u, v, w,                                 &
    D1D, D1D_tr, Lift_mat,                   &
    VMapM, VMapP, normal_fn, Escale, Fscale, &
    Nq, Np, NfpTot, Ne, NeA )
    implicit none
    integer, intent(in) :: Nq
    integer, intent(in) :: Np
    integer, intent(in) :: NfpTot
    integer, intent(in) :: Ne
    integer, intent(in) :: NeA
    real(RP), intent(in) :: u(Np,NeA)
    real(RP), intent(in) :: v(Np,NeA)
    real(RP), intent(in) :: w(Np,NeA)
    real(RP), intent(in) :: D1D(Nq,Nq)
    real(RP), intent(in) :: D1D_tr(Nq,Nq)
    real(RP), intent(in) :: Lift_mat(Nq,Nq,Nq,6)
    integer, intent(in) :: VMapM(NfpTot,Ne)
    integer, intent(in) :: VMapP(NfpTot,Ne)
    real(RP), intent(in) :: normal_fn(NfpTot,Ne,3)
    real(RP), intent(in) :: Escale(Np,Ne,3)
    real(RP), intent(in) :: Fscale(NfpTot,Ne)
    !------------------------------------------------------------------------------
    call no_cuda()
    return
  end subroutine advect3d_eq_cuda_setup

  function advect3d_eq_cuda_fused_available() result( available )
    implicit none
    logical :: available
    !------------------------------------------------------------------------------
    available = .false.
    return
  end function advect3d_eq_cuda_fused_available

  function advect3d_eq_cuda_tensorcore_available() result( available )
    implicit none
    logical :: available
    !------------------------------------------------------------------------------
    available = .false.
    return
  end function advect3d_eq_cuda_tensorcore_available

  function advect3d_eq_cuda_kernel_available( kernel_type ) result( available )
    implicit none
    character(len=*), intent(in) :: kernel_type
    logical :: available
    !------------------------------------------------------------------------------
    available = .false.
    return
  end function advect3d_eq_cuda_kernel_available

  subroutine cal_tend_fused_cuda()
    implicit none
    !------------------------------------------------------------------------------
    call no_cuda()
    return
  end subroutine cal_tend_fused_cuda

  subroutine cal_tend_fused_oddeven_cuda()
    implicit none
    !------------------------------------------------------------------------------
    call no_cuda()
    return
  end subroutine cal_tend_fused_oddeven_cuda

  subroutine cal_tend_fused_tensorcore_cuda()
    implicit none
    !------------------------------------------------------------------------------
    call no_cuda()
    return
  end subroutine cal_tend_fused_tensorcore_cuda

  subroutine cal_tend_fused_oddeven_tensorcore_cuda()
    implicit none
    !------------------------------------------------------------------------------
    call no_cuda()
    return
  end subroutine cal_tend_fused_oddeven_tensorcore_cuda

  subroutine cal_elembnd_flux_cuda()
    implicit none
    !------------------------------------------------------------------------------
    call no_cuda()
    return
  end subroutine cal_elembnd_flux_cuda

  subroutine cal_dqdt_cuda()
    implicit none
    !------------------------------------------------------------------------------
    call no_cuda()
    return
  end subroutine cal_dqdt_cuda

  subroutine cal_dqdt_oddeven_cuda()
    implicit none
    !------------------------------------------------------------------------------
    call no_cuda()
    return
  end subroutine cal_dqdt_oddeven_cuda

  subroutine cal_dqdt_tensorcore_cuda()
    implicit none
    !------------------------------------------------------------------------------
    call no_cuda()
    return
  end subroutine cal_dqdt_tensorcore_cuda

  subroutine cal_dqdt_oddeven_tensorcore_cuda()
    implicit none
    !------------------------------------------------------------------------------
    call no_cuda()
    return
  end subroutine cal_dqdt_oddeven_tensorcore_cuda

  subroutine copy_q_to_device( q )
    implicit none
    real(RP), intent(in) :: q(*)
    !------------------------------------------------------------------------------
    call no_cuda()
    return
  end subroutine copy_q_to_device

  subroutine copy_dqdt_to_host( dqdt )
    implicit none
    real(RP), intent(inout) :: dqdt(*)
    !------------------------------------------------------------------------------
    call no_cuda()
    return
  end subroutine copy_dqdt_to_host

  subroutine copy_ebnd_flux_to_host( ebnd_flux )
    implicit none
    real(RP), intent(inout) :: ebnd_flux(*)
    !------------------------------------------------------------------------------
    call no_cuda()
    return
  end subroutine copy_ebnd_flux_to_host

  subroutine no_cuda()
    use, intrinsic :: iso_fortran_env, only: error_unit
    implicit none
    !------------------------------------------------------------------------------
    write(error_unit,'(A)') 'Error: this TendencyKernel_Type requires a CUDA Fortran build (only "CPU" does not).'
    write(error_unit,'(A)') '       make FC=nvfortran FFLAGS="-O3 -mp -cuda -gpu=cc120"'
    flush(error_unit)
    error stop 1
  end subroutine no_cuda
end module mod_advect3d_eq_cuda
