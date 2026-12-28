#pragma once

#include <Eigen/SparseCholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <vector>

// Equation (37). Factor each consistent mass matrix once on its test space.
// The phase test space includes active nodes with zero residual load.
class Riesz {
    using Matrix = Eigen::SparseMatrix<double>;
    struct Block {
        std::vector<dof_id_type> ids;
        Eigen::SimplicialLDLT<Matrix> factor;
    };
    std::array<Block, 4> blocks;

public:
    Riesz(const MeshBase& mesh, const DofMap& dof,
          const std::vector<unsigned int>& variables,
          const std::map<dof_id_type, Real>& fixed) {
        libmesh_error_msg_if(mesh.comm().size() != 1 || variables.size() != blocks.size(),
                             "Expected a serial mesh with fields phi, u, v and p");
        for (std::size_t k = 0; k < blocks.size(); ++k) {
            auto& block = blocks[k];
            const auto variable = variables[k];
            std::vector<dof_id_type> ids;
            dof.local_variable_indices(ids, variable);
            std::map<dof_id_type, int> index;
            for (auto d : ids)
                if (k == 0 || !fixed.count(d))
                    index.emplace(d, 0);
            for (auto& item : index) {
                item.second = static_cast<int>(block.ids.size());
                block.ids.push_back(item.first);
            }

            // The highest degree in the P2 mass integrand is four.
            QGauss rule(mesh.mesh_dimension(), FIFTH);
            auto fe = FEBase::build(mesh.mesh_dimension(), dof.variable_type(variable));
            fe->attach_quadrature_rule(&rule);
            const auto& weight = fe->get_JxW();
            const auto& basis = fe->get_phi();
            std::vector<Eigen::Triplet<double>> entries;
            for (const auto* element : mesh.active_local_element_ptr_range()) {
                dof.dof_indices(element, ids, variable);
                fe->reinit(element);
                for (std::size_t i = 0; i < ids.size(); ++i) {
                    const auto row = index.find(ids[i]);
                    if (row == index.end())
                        continue;
                    for (std::size_t j = 0; j < ids.size(); ++j) {
                        const auto col = index.find(ids[j]);
                        if (col == index.end())
                            continue;
                        double value = 0.0;
                        for (std::size_t q = 0; q < weight.size(); ++q)
                            value += weight[q] * basis[i][q] * basis[j][q];
                        if (value != 0.0)
                            entries.emplace_back(row->second, col->second, value);
                    }
                }
            }
            Matrix mass(block.ids.size(), block.ids.size());
            mass.setFromTriplets(entries.begin(), entries.end());
            mass.makeCompressed();
            block.factor.compute(mass);
            libmesh_error_msg_if(block.factor.info() != Eigen::Success ||
                                 (block.factor.vectorD().array() <= 0).any(),
                                 "Mass factorization is not positive definite");
        }
    }

    // Return squared dual norms for phase, momentum and incompressibility.
    std::array<double, 3> squared(const std::vector<Number>& load) const {
        constexpr int groups[] = {0, 1, 1, 2};
        std::array<double, 3> result{};
        for (std::size_t k = 0; k < blocks.size(); ++k) {
            const auto& block = blocks[k];
            Eigen::VectorXd rhs(block.ids.size());
            for (std::size_t i = 0; i < block.ids.size(); ++i)
                rhs[i] = load[block.ids[i]];
            const Eigen::VectorXd coefficient = block.factor.solve(rhs);
            const double value = rhs.dot(coefficient);
            libmesh_error_msg_if(block.factor.info() != Eigen::Success ||
                                 !std::isfinite(value) || value < -1e-20,
                                 "Invalid Riesz quadratic form");
            result[groups[k]] += std::max(0.0, value);
        }
        return result;
    }
};
