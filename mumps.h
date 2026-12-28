#pragma once

#include <dmumps_c.h>
#include <cmath>
#include <limits>
#include <vector>

// Sequential symmetric indefinite factorization. MUMPS uses one-based
// coordinates for the lower triangle and column-major right-hand sides.
class Mumps {
    DMUMPS_STRUC_C id{};
    std::vector<MUMPS_INT> rows, cols;
    std::vector<double> values;

    void call(int job) {
        id.job = job;
        dmumps_c(&id);
        libmesh_error_msg_if(id.infog[0] < 0, "MUMPS job " << job
            << " failed with INFOG(1:2) = " << id.infog[0] << ", " << id.infog[1]);
    }

    void factor(SparseMatrix<Number>& A, bool keep_zeros) {
        const auto limit = std::numeric_limits<MUMPS_INT>::max();
        libmesh_error_msg_if(A.m() != A.n() || A.m() > static_cast<std::size_t>(limit),
                             "Invalid matrix size for MUMPS");
        bool reuse = !rows.empty() && id.n == static_cast<MUMPS_INT>(A.m());
        values.clear();
        std::vector<numeric_index_type> columns;
        std::vector<Number> entries;
        for (numeric_index_type i = 0; i < A.m(); ++i) {
            A.get_row(i, columns, entries);
            for (std::size_t j = 0; j < columns.size(); ++j) {
                if (columns[j] > i || (!keep_zeros && entries[j] == 0.0))
                    continue;
                const MUMPS_INT row = i + 1, col = columns[j] + 1;
                const auto k = values.size();
                if (k == rows.size()) {
                    rows.push_back(row);
                    cols.push_back(col);
                    reuse = false;
                } else if (rows[k] != row || cols[k] != col) {
                    rows[k] = row;
                    cols[k] = col;
                    reuse = false;
                }
                values.push_back(entries[j]);
            }
        }
        libmesh_error_msg_if(values.size() > static_cast<std::size_t>(limit),
                             "Too many matrix entries for MUMPS");
        if (values.size() != rows.size()) {
            rows.resize(values.size());
            cols.resize(values.size());
            reuse = false;
        }
        id.n = A.m();
        id.nz = values.size();
        id.irn = rows.data();
        id.jcn = cols.data();
        id.a = values.data();
        if (!reuse)
            call(1);  // Symbolic analysis only for a new pattern.
        call(2);
    }

public:
    Mumps() {
        id.par = 1;
        id.sym = 2;
        id.comm_fortran = -987654;  // MUMPS default communicator.
        call(-1);
        id.icntl[0] = id.icntl[1] = id.icntl[2] = -1;
        id.icntl[3] = 0;
        id.icntl[6] = 5;
        id.icntl[13] = 1000;
        id.icntl[27] = 1;
        id.cntl[0] = 1e-6;
    }
    Mumps(const Mumps&) = delete;
    Mumps& operator=(const Mumps&) = delete;
    ~Mumps() {
        id.job = -2;
        dmumps_c(&id);
    }

    int negative_pivots() const { return id.infog[11]; }  // INFOG(12)

    void solve(SparseMatrix<Number>& A, StateVec& x, const StateVec& b,
               const StateVec* second_rhs = nullptr, StateVec* second_x = nullptr) {
        libmesh_error_msg_if((second_rhs == nullptr) != (second_x == nullptr),
                             "Missing second right-hand side or solution");
        // Keep structural zeros for the two Newton systems so changes in
        // the active set usually require only a new numerical factorization.
        factor(A, second_rhs != nullptr);
        std::vector<double> rhs;
        b.localize(rhs);
        if (second_rhs) {
            std::vector<double> extra;
            second_rhs->localize(extra);
            rhs.insert(rhs.end(), extra.begin(), extra.end());
        }
        id.nrhs = second_rhs ? 2 : 1;
        id.lrhs = id.n;
        id.rhs = rhs.data();
        call(3);
        id.rhs = nullptr;

        auto unpack = [&](StateVec& y, const StateVec& load, std::size_t offset) {
            for (numeric_index_type i = 0; i < A.m(); ++i)
                y.set(i, rhs[offset + i]);
            y.close();
            auto residual = load.zero_clone();
            A.vector_mult(*residual, y);
            residual->add(-1.0, load);
            residual->close();
            libmesh_error_msg_if(!std::isfinite(residual->l2_norm()),
                                 "Nonfinite MUMPS residual");
        };
        unpack(x, b, 0);
        if (second_rhs)
            unpack(*second_x, *second_rhs, A.m());
    }
};
