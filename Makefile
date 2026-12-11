ifeq ($(origin FC), default)
FC      = gfortran
endif
FFLAGS ?= -O3 -fopenmp

# CUDA Fortran build (NVIDIA HPC SDK), enables TendencyKernel_Type = "CUDA":
#   make FC=nvfortran FFLAGS="-O3 -mp -cuda -gpu=cc120"    # RTX PRO 6000 Blackwell
#   make FC=nvfortran FFLAGS="-O3 -mp -cuda -gpu=cc90"     # GH200
# Other builds link a stub in place of the CUDA Fortran kernels.
ifneq (,$(findstring -cuda,$(FFLAGS)))
CUDA_OBJ = mod_advect3d_eq_cuda.o
else
CUDA_OBJ = mod_advect3d_eq_cuda_stub.o
endif

TARGET = scale-dg_extraction
OBJS   = mod_common.o         \
         mod_mesh.o                \
		 mod_dg_optr_kernel_opt1.o \
		 mod_dg_optr_kernel.o      \
		 $(CUDA_OBJ)               \
		 mod_advect3d_eq.o         \
		 main.o

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(FC) $(FFLAGS) -o $@ $^

%.f90 : %.F90.erb
	erb $< > $@

.SUFFIXES:
.SUFFIXES: .o .f90 .c .erb .mod

mod_dg_optr_kernel_opt1.f90: mod_dg_optr_kernel_opt1.F90.erb


%.o: %.f90
	$(FC) $(FFLAGS) -c $<

%.o: %.cuf
	$(FC) $(FFLAGS) -c $<


# Dependency
mod_mesh.o: mod_common.o
mod_dg_optr_kernel_opt1.o: mod_common.o
mod_dg_optr_kernel.o: mod_common.o mod_dg_optr_kernel_opt1.o
$(CUDA_OBJ): mod_common.o
mod_advect3d_eq.o: mod_common.o mod_dg_optr_kernel.o $(CUDA_OBJ)
main.o: mod_mesh.o mod_advect3d_eq.o $(CUDA_OBJ)

clean:
	rm -f $(TARGET) *.o *.mod
