# A constraint-preserving regularized Newton method for phase-field topology optimization of Stokes flows

Code accompanying the paper

> **A constraint-preserving regularized Newton method for phase-field topology optimization of Stokes flows**  
> Jing Guo, Dong Wang, Li Luo

---

## Abstract

In this paper, we propose a constraint-preserving regularized Newton method for phase-field topology optimization of Stokes flow. The method seeks a first-order stationary design while preserving the phase bounds and prescribed fluid volume. A primal–dual active-set iteration updates the volume and bound multipliers from the Karush–Kuhn–Tucker (KKT) conditions. We design a scalar multiplier correction to enforce volume tangency of the coupled Newton direction and construct a weighted projection that retains the active phase values while enforcing the bound and volume constraints. We prove that, at a fixed iterate with a nonsingular discrete Stokes matrix, the Newton direction system has a unique solution for sufficiently large regularization. We also establish uniqueness and constraint preservation of the weighted projection and derive its scalar representation. Energy and residual tests select trial steps, and residual prediction guides regularization updates. Ablation tests show that the volume-tangent correction accelerates residual reduction and that restricted projection prevents phase-bound violations and the associated interface distortion. Numerical results demonstrate efficient residual reduction with feasible designs in two dimensions compared to the general nonlinear solver [IPOPT](https://doi.org/10.1007/s10107-004-0559-y) and applicability to three-dimensional multiport and obstacle problems.

## Run the solver

Example 1 requires C++17, Make, libMesh with Eigen support, sequential MUMPS and Python 3.10+. Set `MUMPS_PREFIX` if MUMPS is installed outside `/usr/local`.

```sh
python3 -m pip install "numpy>=1.23" "matplotlib>=3.7"
make reproduce
```

This runs Algorithm 1 and both ablation variants at $N=128$ and saves the CSV files and plots in `output/`. Use `make run` for Algorithm 1 alone.

After the run, use `make -n clean` to preview the files or `make clean` to remove the executable, CSV files and plots for all mesh sizes.
