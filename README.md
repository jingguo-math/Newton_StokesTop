# A constraint-preserving regularized Newton method for phase-field topology optimization of Stokes flows
Code accompanying the paper: 

> **A constraint-preserving regularized Newton method for phase-field topology optimization of Stokes flows**  
> Jing Guo, Dong Wang, Li Luo 

---
## Abstract

In this paper, we propose a constraint-preserving regularized Newton method for phase-field topology optimization of Stokes flow. The method seeks a first-order stationary design while
preserving the phase bounds and prescribed fluid volume. A primal--dual active-set iteration updates the volume and bound multipliers from the Karush--Kuhn--Tucker (KKT) conditions. We design a scalar multiplier correction to enforce volume tangency of the coupled Newton direction and construct a weighted projection that retains the active phase values while
enforcing the bound and volume constraints. We prove that, at a fixed iterate with a nonsingular discrete Stokes matrix, the Newton direction system has a unique solution for sufficiently large regularization. We also establish uniqueness and constraint preservation of the weighted projection and derive its scalar representation.  Energy and residual tests select trial steps, and residual prediction guides regularization updates. Ablation tests show that the volume-tangent correction accelerates residual reduction and that restricted projection prevents phase-bound violations and the associated interface distortion. Numerical results demonstrate efficient residual reduction with feasible designs in two dimensions compared to the general nonlinear solver IPOPT~\cite{WachterBiegler2006}
and applicability to three-dimensional multiport and obstacle problems.
