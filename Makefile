-include .local.mk
LIBMESH_CONFIG ?= libmesh-config
MUMPS_PREFIX ?= /usr/local
MUMPS_LIBS ?= -ldmumps_seq
PYTHON ?= python3
N ?= 128
K ?= 200

export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1

.PHONY: all run reproduce clean
all: output/pipe_bend

output/pipe_bend: main.cpp $(wildcard *.h) Makefile
	@command -v "$(LIBMESH_CONFIG)" >/dev/null || { echo "Set LIBMESH_CONFIG to the path of libmesh-config"; exit 1; }
	@mkdir -p output
	$(shell $(LIBMESH_CONFIG) --cxx) $(shell $(LIBMESH_CONFIG) --cppflags) \
	  $(shell $(LIBMESH_CONFIG) --cxxflags) $(shell $(LIBMESH_CONFIG) --include) \
	  -std=c++17 -I"$(MUMPS_PREFIX)/include" $(CPPFLAGS) $(CXXFLAGS) $< -o $@ \
	  $(shell $(LIBMESH_CONFIG) --libs) -L"$(MUMPS_PREFIX)/lib" \
	  -Wl,-rpath,"$(MUMPS_PREFIX)/lib" $(MUMPS_LIBS) $(LDFLAGS)

run: output/pipe_bend
	./output/pipe_bend algorithm1 $(N) $(K)
	$(PYTHON) plot.py --mesh $(N) --algorithm-only

reproduce: output/pipe_bend
	./output/pipe_bend algorithm1 $(N) $(K)
	./output/pipe_bend unbordered $(N) $(K)
	./output/pipe_bend unprojected $(N) $(K)
	$(PYTHON) plot.py --mesh $(N)

# Restrict cleanup to solver and plot filenames for numeric mesh sizes.
clean:
	@test ! -L output || { echo "Refusing to clean a symlinked output directory"; exit 1; }
	$(RM) output/pipe_bend $(shell printf '%s\n' output/*_N* | grep -E \
	  -e '^output/(algorithm1|unbordered|unprojected)_N[0-9]+\.csv$$' \
	  -e '^output/(constraints(_algorithm1)?|residuals)_N[0-9]+\.(pdf|png)$$')
	@rmdir output 2>/dev/null || true
