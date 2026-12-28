#pragma once

// Assemble the KKT residual and, when requested, its regularized Jacobian.
// The phase and pressure use the same P1 basis, the velocity components use P2.
inline void assemble(const MeshBase& mesh, const StateVec& x_g,
                     Real lambda_v, Real sigma,
                     const std::map<dof_id_type, Real>& bc_map,
                     bool fix_phi, const StateVec* phi_pin_codes,
                     const DofMap& dof_map,
                     unsigned int phi_var, unsigned int u_var,
                     unsigned int v_var, unsigned int p_var,
                     const FEType& fe_phi_t, const FEType& fe_vel_t,
                     SparseMatrix<Number>* K, StateVec& R,
                     Real* energy_out, const StateVec& weights)
{
    const unsigned int dim = mesh.mesh_dimension();
    auto fe_p = FEBase::build(dim, fe_phi_t);
    auto fe_v = FEBase::build(dim, fe_vel_t);
    QGauss qrule(dim, SIXTH);
    fe_p->attach_quadrature_rule(&qrule);
    fe_v->attach_quadrature_rule(&qrule);

    const auto& JxW   = fe_p->get_JxW();
    const auto& phi_s = fe_p->get_phi();
    const auto& dphi  = fe_p->get_dphi();
    const auto& vel_s = fe_v->get_phi();
    const auto& dvel  = fe_v->get_dphi();

    if (K) K->zero();
    R.zero();
    Real energy = 0.0;
    std::vector<dof_id_type> phid, ud, vd, pd, all_dofs;
    DenseMatrix<Number> Ke, block;
    DenseVector<Number> Fe;

    for (const auto* elem : mesh.active_local_element_ptr_range()) {
        dof_map.dof_indices(elem, phid, phi_var);
        dof_map.dof_indices(elem, ud, u_var);
        dof_map.dof_indices(elem, vd, v_var);
        dof_map.dof_indices(elem, pd, p_var);
        fe_p->reinit(elem);
        fe_v->reinit(elem);

        const int NPH = phid.size(), NV = ud.size(), NP = pd.size();
        const int U = NPH, V = U + NV, P = V + NV, N = P + NP;
        const std::vector<dof_id_type>* fields[] = {&phid, &ud, &vd, &pd};
        const int offsets[] = {0, U, V, P};
        all_dofs.clear();
        for (const auto* field : fields)
            all_dofs.insert(all_dofs.end(), field->begin(), field->end());

        if (K) {
            Ke.resize(N, N);
            Ke.zero();
        }
        Fe.resize(N);
        Fe.zero();
        for (unsigned int q = 0; q < qrule.n_points(); ++q) {
            Real ph = 0.0, u = 0.0, v = 0.0, p = 0.0;
            RealGradient gph, gu, gv;
            for (int j = 0; j < NPH; ++j) {
                ph  += phi_s[j][q] * x_g(phid[j]);
                gph += dphi[j][q]  * x_g(phid[j]);
            }
            for (int j = 0; j < NV; ++j) {
                u  += vel_s[j][q] * x_g(ud[j]);
                v  += vel_s[j][q] * x_g(vd[j]);
                gu += dvel[j][q]  * x_g(ud[j]);
                gv += dvel[j][q]  * x_g(vd[j]);
            }
            for (int j = 0; j < NP; ++j)
                p += phi_s[j][q] * x_g(pd[j]);

            const Real alpha = g_alpha0 * (1.0 - ph) * (1.0 - ph);
            const Real da = -2.0 * g_alpha0 * (1.0 - ph);
            const Real u2 = u*u + v*v;
            const Real Fp = ph*(ph - 1.0)*(ph - 0.5);
            const Real Fpp = 3.0*ph*ph - 3.0*ph + 0.5;
            const Real w = JxW[q];
            if (energy_out) {
                const Real grad_u2 = gu*gu + gv*gv;
                const Real F = 0.25*ph*ph*(1.0-ph)*(1.0-ph);
                energy += w * (0.5*g_gamma*(grad_u2 + alpha*u2)
                               + g_eta*(0.5*g_eps*(gph*gph) + F/g_eps));
            }

            // Phase stationarity.
            for (int i = 0; i < NPH; ++i) {
                const Real bi = phi_s[i][q];
                Fe(i) += w * (g_eps*g_eta * (gph * dphi[i][q])
                              + (g_eta/g_eps) * Fp * bi
                              - g_gamma*g_alpha0*(1.0 - ph) * u2 * bi
                              + lambda_v * bi);
                if (!K) continue;
                for (int j = 0; j < NPH; ++j)
                    Ke(i, j) += w * (g_eps*g_eta * (dphi[i][q] * dphi[j][q])
                                     + (g_eta/g_eps) * Fpp * bi * phi_s[j][q]
                                     + g_gamma*g_alpha0 * u2 * bi * phi_s[j][q]);
                for (int j = 0; j < NV; ++j) {
                    Ke(i, U+j) += w * (-2.0*g_gamma*g_alpha0*(1.0-ph)*u * bi*vel_s[j][q]);
                    Ke(i, V+j) += w * (-2.0*g_gamma*g_alpha0*(1.0-ph)*v * bi*vel_s[j][q]);
                }
            }

            // Momentum and incompressibility.
            for (int i = 0; i < NV; ++i) {
                Fe(U+i) += w * (g_gamma*((gu * dvel[i][q]) + alpha*u*vel_s[i][q])
                                + p * dvel[i][q](0));
                Fe(V+i) += w * (g_gamma*((gv * dvel[i][q]) + alpha*v*vel_s[i][q])
                                + p * dvel[i][q](1));
                if (!K) continue;
                for (int j = 0; j < NPH; ++j) {
                    Ke(U+i, j) += w * g_gamma * da * phi_s[j][q] * u * vel_s[i][q];
                    Ke(V+i, j) += w * g_gamma * da * phi_s[j][q] * v * vel_s[i][q];
                }
                for (int j = 0; j < NV; ++j) {
                    const Real aij = w * g_gamma * ((dvel[i][q]*dvel[j][q])
                                                    + alpha*vel_s[i][q]*vel_s[j][q]);
                    Ke(U+i, U+j) += aij;
                    Ke(V+i, V+j) += aij;
                }
                for (int j = 0; j < NP; ++j) {
                    Ke(U+i, P+j) += w * phi_s[j][q] * dvel[i][q](0);
                    Ke(V+i, P+j) += w * phi_s[j][q] * dvel[i][q](1);
                }
            }
            for (int i = 0; i < NP; ++i) {
                Fe(P+i) += w * (gu(0) + gv(1)) * phi_s[i][q];
                if (!K) continue;
                for (int j = 0; j < NV; ++j) {
                    Ke(P+i, U+j) += w * dvel[j][q](0) * phi_s[i][q];
                    Ke(P+i, V+j) += w * dvel[j][q](1) * phi_s[i][q];
                }
            }
        }

        // Eliminate prescribed degrees of freedom symmetrically. The initial
        // Stokes solve holds every phase value fixed. Otherwise phase codes are
        // 0 (inactive), 1 (lower bound), 2 (upper bound), 3 (current value).
        for (int i = 0; i < N; ++i) {
            const auto d = all_dofs[i];
            Real g;
            if (i < NPH) {
                const int code = fix_phi ? 3 :
                    (phi_pin_codes ? static_cast<int>(std::lround((*phi_pin_codes)(d))) : 0);
                if (code == 0) continue;
                libmesh_error_msg_if(code < 1 || code > 3, "Invalid phase code at DOF " << d);
                g = code == 1 ? 0.0 : (code == 2 ? 1.0 : x_g(d));
            } else {
                const auto it = bc_map.find(d);
                if (it == bc_map.end()) continue;
                g = it->second;
            }
            const Real violation = x_g(d) - g;
            if (K) {
                for (int j = 0; j < N; ++j) {
                    if (j != i) Fe(j) -= Ke(j, i) * violation;
                    Ke(j, i) = 0.0;
                }
                for (int j = 0; j < N; ++j) Ke(i, j) = 0.0;
                Ke(i, i) = 1.0;
            }
            Fe(i) = violation;
        }

        // Preserve structural zeros within the coupled blocks for MUMPS.
        if (K) {
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) {
                    const bool velocity_a = a == 1 || a == 2;
                    const bool velocity_b = b == 1 || b == 2;
                    if (a != b && velocity_a == velocity_b) continue;
                    block.resize(fields[a]->size(), fields[b]->size());
                    for (unsigned int i = 0; i < block.m(); ++i)
                        for (unsigned int j = 0; j < block.n(); ++j)
                            block(i, j) = Ke(offsets[a]+i, offsets[b]+j);
                    K->add_matrix(block, *fields[a], *fields[b]);
                }
        }
        R.add_vector(Fe, all_dofs);
    }

    // Apply the lumped regularization once per inactive phase node.
    if (K && !fix_phi && sigma != 0.0) {
        std::vector<dof_id_type> phase;
        dof_map.local_variable_indices(phase, phi_var);
        for (const auto d : phase) {
            if (phi_pin_codes && std::lround((*phi_pin_codes)(d)) != 0) continue;
            K->add(d, d, sigma * weights(d));
        }
    }
    if (K) K->close();
    R.close();
    if (energy_out) {
        mesh.comm().sum(energy);
        *energy_out = energy;
    }
}
