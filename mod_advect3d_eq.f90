!-------------------------------------------------------------------------------
!> module mesh
!!
!! @par Description
!!      A module to calculate the tendency 3D advection equation
!!
!! @author Yuta Kawai, Xuanzhengbo Ren, Team SCALE
!<
module mod_advect3d_eq
  use mod_common, only: RP, &
  Timer, Timer_start, Timer_stop, Timer_elapsed
  implicit none
  private

  public :: setup_advect3d_eq_setup
  public :: setup_advect3d_eq_finalize
  public :: advect3d_eq_cal_tend

  type(Timer) :: timer_ebnd_flux
  type(Timer) :: timer_dqdt
  type(Timer) :: timer_tend_fused

  integer :: tend_kernel_typeid !< The type ID of the tendency kernels

  !> ID of the original kernels on the host
  integer, parameter :: TEND_KERNEL_TYPEID_CPU  = 1
  !> ID of the CUDA Fortran kernels (mod_advect3d_eq_cuda.cuf)
  integer, parameter :: TEND_KERNEL_TYPEID_CUDA = 2
  !> ID of the fused CUDA Fortran kernel (element boundary flux + dqdt in one kernel)
  integer, parameter :: TEND_KERNEL_TYPEID_FUSED = 3
  !> ID of the CUDA Fortran kernels with the odd-even decomposition in cal_dqdt
  integer, parameter :: TEND_KERNEL_TYPEID_ODDEVEN = 4
  !> ID of the fused CUDA Fortran kernel with the odd-even decomposition
  integer, parameter :: TEND_KERNEL_TYPEID_FUSED_ODDEVEN = 5
  !> ID of the CUDA Fortran kernels with the derivatives of cal_dqdt on the FP64 tensor cores
  integer, parameter :: TEND_KERNEL_TYPEID_TENSORCORE = 6
  !> ID of the fused CUDA Fortran kernel with the derivatives on the FP64 tensor cores
  integer, parameter :: TEND_KERNEL_TYPEID_FUSED_TENSORCORE = 7
  !> ID of the CUDA Fortran kernels with the odd-even decomposition on the FP64 tensor cores in cal_dqdt
  integer, parameter :: TEND_KERNEL_TYPEID_ODDEVEN_TENSORCORE = 8
  !> ID of the fused CUDA Fortran kernel with the odd-even decomposition on the FP64 tensor cores
  integer, parameter :: TEND_KERNEL_TYPEID_FUSED_ODDEVEN_TENSORCORE = 9

  !- Comparison of the CUDA kernels with the host kernels (TendencyKernel_Check)
  logical :: tend_kernel_check = .false.
  integer :: check_ncall = 0
  real(RP) :: check_flux_maxdiff = 0.0_RP, check_flux_maxref = 0.0_RP
  real(RP) :: check_dqdt_maxdiff = 0.0_RP, check_dqdt_maxref = 0.0_RP
  real(RP), allocatable :: check_flux_cuda(:,:), check_flux_ref(:,:)
  real(RP), allocatable :: check_dqdt_cuda(:,:), check_dqdt_ref(:,:)
contains
  !> Setup
  !! u, v, w are constant in time. The CUDA kernels use the copy that is made here.
!OCL SERIAL
  subroutine setup_advect3d_eq_setup( tend_kernel_type, tend_kernel_check_, & ! (in)
    u, v, w,                                 & ! (in)
    D1D, D1D_tr, Lift_mat,                   & ! (in)
    VMapM, VMapP, normal_fn, Escale, Fscale, & ! (in)
    Nq, Np, NfpTot, Ne, NeA )                  ! (in)
    use, intrinsic :: iso_fortran_env, only: error_unit
    use mod_advect3d_eq_cuda, only: advect3d_eq_cuda_setup, &
      advect3d_eq_cuda_kernel_available
    implicit none
    character(len=*), intent(in) :: tend_kernel_type
    logical, intent(in) :: tend_kernel_check_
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

    select case( trim(tend_kernel_type) )
    case ("CPU")
      tend_kernel_typeid = TEND_KERNEL_TYPEID_CPU
    case ("CUDA")
      tend_kernel_typeid = TEND_KERNEL_TYPEID_CUDA
    case ("FUSED")
      tend_kernel_typeid = TEND_KERNEL_TYPEID_FUSED
    case ("ODDEVEN")
      tend_kernel_typeid = TEND_KERNEL_TYPEID_ODDEVEN
    case ("FUSED_ODDEVEN")
      tend_kernel_typeid = TEND_KERNEL_TYPEID_FUSED_ODDEVEN
    case ("TENSORCORE")
      tend_kernel_typeid = TEND_KERNEL_TYPEID_TENSORCORE
    case ("FUSED_TENSORCORE")
      tend_kernel_typeid = TEND_KERNEL_TYPEID_FUSED_TENSORCORE
    case ("ODDEVEN_TENSORCORE")
      tend_kernel_typeid = TEND_KERNEL_TYPEID_ODDEVEN_TENSORCORE
    case ("FUSED_ODDEVEN_TENSORCORE")
      tend_kernel_typeid = TEND_KERNEL_TYPEID_FUSED_ODDEVEN_TENSORCORE
    case default
      write(error_unit,'(2A)') "Error: unsupported TendencyKernel_Type: ", trim(tend_kernel_type)
      flush(error_unit)
      error stop 1
    end select

    if ( tend_kernel_typeid /= TEND_KERNEL_TYPEID_CPU ) then
      call advect3d_eq_cuda_setup( &
        u, v, w,                                 & ! (in)
        D1D, D1D_tr, Lift_mat,                   & ! (in)
        VMapM, VMapP, normal_fn, Escale, Fscale, & ! (in)
        Nq, Np, NfpTot, Ne, NeA )                  ! (in)

      if ( .not. advect3d_eq_cuda_kernel_available( trim(tend_kernel_type) ) ) then
        write(error_unit,'(3A,I0,A)') &
          'Error: TendencyKernel_Type = "', trim(tend_kernel_type), &
          '" is not available on this GPU for PolyOrder = ', Nq-1, ' (shared memory).'
        write(error_unit,'(A)') '       Use TendencyKernel_Type = "CUDA" or "ODDEVEN".'
        flush(error_unit)
        error stop 1
      end if

      tend_kernel_check = tend_kernel_check_
      if ( tend_kernel_check ) then
        allocate( check_flux_cuda(NfpTot,Ne), check_flux_ref(NfpTot,Ne) )
        allocate( check_dqdt_cuda(Np,NeA), check_dqdt_ref(Np,NeA) )
      end if
    end if
    return
  end subroutine setup_advect3d_eq_setup
  !> Finalize
!OCL SERIAL
  subroutine setup_advect3d_eq_finalize()
    implicit none
    !------------------------------------------------------------------------------
    if ( is_fused_kernel() ) then
      write(*,'(A30,ES24.5)') "Fused boundary flux + dqdt:", Timer_elapsed(timer_tend_fused)
    else
      write(*,'(A30,ES24.5)') "Element boundary flux:", Timer_elapsed(timer_ebnd_flux)
      write(*,'(A30,ES24.5)') "Volume derivate + surface lift:", Timer_elapsed(timer_dqdt)
    end if
    if ( tend_kernel_check ) then
      write(*,'(A,I0,A)') "= CUDA kernels compared with the host kernels (", check_ncall, " calls)"
      if ( .not. is_fused_kernel() ) &
        write(*,'(A30,ES12.3,A,ES12.3)') "Element boundary flux:", &
        check_flux_maxdiff, "  max|diff|, max|host| =", check_flux_maxref
      write(*,'(A30,ES12.3,A,ES12.3)') "dqdt:", &
        check_dqdt_maxdiff, "  max|diff|, max|host| =", check_dqdt_maxref
    end if
    return
  end subroutine setup_advect3d_eq_finalize

  !> Calculate the tendency of 3D advection equation
  !!
  !! The CUDA kernels work on the device copies of the fields: the caller copies q
  !! to the device before this call and dqdt to the host after it
  !! (copy_q_to_device, copy_dqdt_to_host in the RK stage loop of main.f90).
!OCL SERIAL
  subroutine advect3d_eq_cal_tend( dqdt, & ! (out)
    q, u, v, w,                              & ! (in)
    D1D, D1D_tr, Lift_mat,                   & ! (in)
    VMapM, VMapP, normal_fn, Escale, Fscale, & ! (in)
    Nq, Np, NfpTot, Ne, NeA )                  ! (in)
    use mod_advect3d_eq_cuda, only: &
      cal_elembnd_flux_cuda, cal_dqdt_cuda, cal_dqdt_oddeven_cuda, &
      cal_dqdt_tensorcore_cuda, cal_dqdt_oddeven_tensorcore_cuda,  &
      cal_tend_fused_cuda, cal_tend_fused_oddeven_cuda,            &
      cal_tend_fused_tensorcore_cuda,                              &
      cal_tend_fused_oddeven_tensorcore_cuda
     implicit none
    integer, intent(in) :: Nq
    integer, intent(in) :: Np
    integer, intent(in) :: NfpTot
    integer, intent(in) :: Ne
    integer, intent(in) :: NeA
    real(RP), intent(out) :: dqdt(Np,NeA)
    real(RP), intent(in) :: q(Np,NeA)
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
    real(RP) :: ebnd_flux(NfpTot,Ne)

    !------------------------------------------------------------

    if ( tend_kernel_typeid == TEND_KERNEL_TYPEID_FUSED_ODDEVEN_TENSORCORE ) then
      call Timer_start(timer_tend_fused)
      call cal_tend_fused_oddeven_tensorcore_cuda()
      call Timer_stop(timer_tend_fused)
    else if ( tend_kernel_typeid == TEND_KERNEL_TYPEID_FUSED_TENSORCORE ) then
      call Timer_start(timer_tend_fused)
      call cal_tend_fused_tensorcore_cuda()
      call Timer_stop(timer_tend_fused)
    else if ( tend_kernel_typeid == TEND_KERNEL_TYPEID_FUSED_ODDEVEN ) then
      call Timer_start(timer_tend_fused)
      call cal_tend_fused_oddeven_cuda()
      call Timer_stop(timer_tend_fused)
    else if ( tend_kernel_typeid == TEND_KERNEL_TYPEID_FUSED ) then
      call Timer_start(timer_tend_fused)
      call cal_tend_fused_cuda()
      call Timer_stop(timer_tend_fused)
    else if ( tend_kernel_typeid == TEND_KERNEL_TYPEID_ODDEVEN ) then
      call Timer_start(timer_ebnd_flux)
      call cal_elembnd_flux_cuda()
      call Timer_stop(timer_ebnd_flux)

      call Timer_start(timer_dqdt)
      call cal_dqdt_oddeven_cuda()
      call Timer_stop(timer_dqdt)
    else if ( tend_kernel_typeid == TEND_KERNEL_TYPEID_ODDEVEN_TENSORCORE ) then
      call Timer_start(timer_ebnd_flux)
      call cal_elembnd_flux_cuda()
      call Timer_stop(timer_ebnd_flux)

      call Timer_start(timer_dqdt)
      call cal_dqdt_oddeven_tensorcore_cuda()
      call Timer_stop(timer_dqdt)
    else if ( tend_kernel_typeid == TEND_KERNEL_TYPEID_TENSORCORE ) then
      call Timer_start(timer_ebnd_flux)
      call cal_elembnd_flux_cuda()
      call Timer_stop(timer_ebnd_flux)

      call Timer_start(timer_dqdt)
      call cal_dqdt_tensorcore_cuda()
      call Timer_stop(timer_dqdt)
    else if ( tend_kernel_typeid == TEND_KERNEL_TYPEID_CUDA ) then
      call Timer_start(timer_ebnd_flux)
      call cal_elembnd_flux_cuda()
      call Timer_stop(timer_ebnd_flux)

      call Timer_start(timer_dqdt)
      call cal_dqdt_cuda()
      call Timer_stop(timer_dqdt)
    else
      call Timer_start(timer_ebnd_flux)
      call cal_elembnd_flux( ebnd_flux,   & ! (out)
         q, u, v, w,                      & ! (in)
         VMapM, VMapP, normal_fn, Fscale, & ! (in)
         Np, NfpTot, Ne, NeA )
      call Timer_stop(timer_ebnd_flux)

      call Timer_start(timer_dqdt)
      call cal_dqdt( dqdt,               & ! (out)
         q, u, v, w,  ebnd_flux,         & ! (in)
         D1D, D1D_tr, Lift_mat,          & ! (in)
         Escale, Nq, Np, NfpTot, Ne, NeA ) ! (in)
      call Timer_stop(timer_dqdt)
    end if

    if ( tend_kernel_check ) then
      call check_cuda_kernels(                   &
        q, u, v, w,                              & ! (in)
        D1D, D1D_tr, Lift_mat,                   & ! (in)
        VMapM, VMapP, normal_fn, Escale, Fscale, & ! (in)
        Nq, Np, NfpTot, Ne, NeA )                  ! (in)
    end if

     return
  end subroutine advect3d_eq_cal_tend

  !> Compare the results of the CUDA kernels with the host kernels (TendencyKernel_Check).
  !! The largest differences are reported at exit. The fused kernels have no boundary
  !! flux on the device, so only dqdt is compared for them.
  subroutine check_cuda_kernels(             &
    q, u, v, w,                              & ! (in)
    D1D, D1D_tr, Lift_mat,                   & ! (in)
    VMapM, VMapP, normal_fn, Escale, Fscale, & ! (in)
    Nq, Np, NfpTot, Ne, NeA )                  ! (in)
    use mod_advect3d_eq_cuda, only: copy_ebnd_flux_to_host, copy_dqdt_to_host
    implicit none
    integer, intent(in) :: Nq
    integer, intent(in) :: Np
    integer, intent(in) :: NfpTot
    integer, intent(in) :: Ne
    integer, intent(in) :: NeA
    real(RP), intent(in) :: q(Np,NeA)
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
    !------------------------------------------------------------

    call copy_dqdt_to_host( check_dqdt_cuda )

    call cal_elembnd_flux( check_flux_ref, & ! (out)
       q, u, v, w,                         & ! (in)
       VMapM, VMapP, normal_fn, Fscale,    & ! (in)
       Np, NfpTot, Ne, NeA )
    call cal_dqdt( check_dqdt_ref,         & ! (out)
       q, u, v, w, check_flux_ref,         & ! (in)
       D1D, D1D_tr, Lift_mat,              & ! (in)
       Escale, Nq, Np, NfpTot, Ne, NeA )     ! (in)

    check_ncall = check_ncall + 1
    if ( .not. is_fused_kernel() ) then
      call copy_ebnd_flux_to_host( check_flux_cuda )
      check_flux_maxdiff = max( check_flux_maxdiff, maxval(abs( check_flux_cuda(:,:) - check_flux_ref(:,:) )) )
      check_flux_maxref  = max( check_flux_maxref,  maxval(abs( check_flux_ref(:,:) )) )
    end if
    check_dqdt_maxdiff = max( check_dqdt_maxdiff, maxval(abs( check_dqdt_cuda(:,1:Ne) - check_dqdt_ref(:,1:Ne) )) )
    check_dqdt_maxref  = max( check_dqdt_maxref,  maxval(abs( check_dqdt_ref(:,1:Ne) )) )
    return
  end subroutine check_cuda_kernels

  !> Whether the selected kernel type is one of the fused kernels
  function is_fused_kernel() result( fused )
    implicit none
    logical :: fused
    !------------------------------------------------------------
    fused = ( tend_kernel_typeid == TEND_KERNEL_TYPEID_FUSED                    &
         .or. tend_kernel_typeid == TEND_KERNEL_TYPEID_FUSED_ODDEVEN            &
         .or. tend_kernel_typeid == TEND_KERNEL_TYPEID_FUSED_TENSORCORE         &
         .or. tend_kernel_typeid == TEND_KERNEL_TYPEID_FUSED_ODDEVEN_TENSORCORE )
    return
  end function is_fused_kernel

  !> Calculate the element boundary flux
!OCL SERIAL
  subroutine cal_elembnd_flux( flux, & ! (out)
    q_, u_, v_, w_,                  & ! (in)
    VMapM, VMapP, normal_fn, Fscale, & ! (in)
    Np, NfpTot, Ne, NeA              ) ! (in)
    implicit none
    integer, intent(in) :: Np
    integer, intent(in) :: NfpTot
    integer, intent(in) :: Ne
    integer, intent(in) :: NeA
    real(RP), intent(out) :: flux(NfpTot,Ne) 
    real(RP), intent(in) :: q_(Np*NeA)
    real(RP), intent(in) :: u_(Np*NeA)
    real(RP), intent(in) :: v_(Np*NeA)
    real(RP), intent(in) :: w_(Np*NeA)
    integer, intent(in) :: VMapM(NfpTot,Ne)
    integer, intent(in) :: VMapP(NfpTot,Ne)
    real(RP), intent(in) :: normal_fn(NfpTot,Ne,3)
    real(RP), intent(in) :: Fscale(NfpTot,Ne)

    integer :: ke
    integer :: iM(NfpTot), iP(NfpTot)
    real(RP) :: qM(NfpTot), qP(NfpTot)
    real(RP) :: VelM(NfpTot), VelP(NfpTot)
    real(RP) :: alpha(NfpTot)

    !------------------------------------------

    !$omp parallel do private(iM,iP,qM,qP,VelM,VelP,alpha)
    do ke = 1, Ne
      iM(:) = VMapM(:,ke)
      iP(:) = VMapP(:,ke)

      qM(:) = q_(iM(:))
      qP(:) = q_(iP(:))

      VelM(:) = &
           u_(iM(:))*normal_fn(:,ke,1) &
         + v_(iM(:))*normal_fn(:,ke,2) &
         + w_(iM(:))*normal_fn(:,ke,3)
     
      VelP(:) = &
           u_(iP(:))*normal_fn(:,ke,1) &
         + v_(iP(:))*normal_fn(:,ke,2) &
         + w_(iP(:))*normal_fn(:,ke,3)

      alpha(:) = 0.5_RP * abs( VelP(:) + VelM(:) )

      flux(:,ke) = 0.5_RP * Fscale(:,ke) * ( &
           qP(:) * VelP(:)                   &
         - qM(:) * VelM(:)                   &
         - alpha(:) * ( qP(:) - qM(:) ) )
    end do
    return
  end subroutine cal_elembnd_flux

  !> Calculate the volume derivative and apply surface lifting
!OCL SERIAL
  subroutine cal_dqdt( dqdt,       & ! (out)
    q, u, v, w, flux_bnd,          & ! (in)
    D1D, D1D_tr, Lift_mat, Escale, & ! (in)
    Nq, Np, NfpTot, Ne, NeA        ) ! (in)

    use mod_dg_optr_kernel, only: &
      tensorprod_divlike_dirXYZ, &
      tensorprod_Lift_hexahedral
    implicit none
    integer, intent(in) :: Nq
    integer, intent(in) :: Np
    integer, intent(in) :: NfpTot
    integer, intent(in) :: Ne
    integer, intent(in) :: NeA
    real(RP), intent(out) :: dqdt(Np,NeA)
    real(RP), intent(in) :: q(Np,NeA)
    real(RP), intent(in) :: u(Np,NeA)
    real(RP), intent(in) :: v(Np,NeA)
    real(RP), intent(in) :: w(Np,NeA)
    real(RP), intent(in) :: flux_bnd(NfpTot,Ne)
    real(RP), intent(in) :: D1D(Nq,Nq)
    real(RP), intent(in) :: D1D_tr(Nq,Nq)
    real(RP), intent(in) :: Lift_mat(Nq,Nq,Nq,6)
    real(RP), intent(in) :: Escale(Np,Ne,3)

    integer :: ke

    real(RP) :: flux_x(Np), flux_y(Np), flux_z(Np)
    real(RP) :: DxFlux(Np), DyFlux(Np), DzFlux(Np)

    real(RP) :: LiftBndFlux(Np)
    !------------------------------------------------------------

    !$omp parallel do private( flux_x, flux_y, flux_z, DxFlux, DyFlux, DzFlux, LiftBndFlux )
    do ke = 1, Ne
      flux_x(:) = q(:,ke) * u(:,ke)
      flux_y(:) = q(:,ke) * v(:,ke)
      flux_z(:) = q(:,ke) * w(:,ke)

      call tensorprod_divlike_dirXYZ( &
        DxFlux, DyFlux, DzFlux,       & ! (out)
        D1D, D1D_tr,                  & ! (in)
        flux_x, flux_y, flux_z, Nq    ) ! (in)

      call tensorprod_Lift_hexahedral( &
        LiftBndFlux,                 & ! (out)
        Lift_mat, flux_bnd(:,ke), Nq ) ! (in)

      dqdt(:,ke) = -( &
           Escale(:,ke,1)*DxFlux(:) &
         + Escale(:,ke,2)*DyFlux(:) &
         + Escale(:,ke,3)*DzFlux(:) &
         + LiftBndFlux(:) )
    end do
    return
  end subroutine cal_dqdt
end module mod_advect3d_eq