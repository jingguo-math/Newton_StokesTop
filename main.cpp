// Example 1: constraint-preserving regularized Newton method for a pipe bend.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "libmesh/libmesh.h"
#include "libmesh/distributed_mesh.h"
#include "libmesh/mesh_generation.h"
#include "libmesh/equation_systems.h"
#include "libmesh/linear_implicit_system.h"
#include "libmesh/fe.h"
#include "libmesh/quadrature_gauss.h"
#include "libmesh/dof_map.h"
#include "libmesh/coupling_matrix.h"
#include "libmesh/elem.h"
#include "libmesh/node.h"
#include "libmesh/dense_matrix.h"
#include "libmesh/dense_vector.h"
#include "libmesh/sparse_matrix.h"
#include "libmesh/numeric_vector.h"

using namespace libMesh;
using StateVec = NumericVector<Number>;
using Ids = std::vector<dof_id_type>;
using Boundary = std::map<dof_id_type, Real>;
constexpr Real g_eps = 0.01, g_eta = 0.01, g_alpha0 = 1e4, g_gamma = 1.0;
constexpr Real beta = 1.0/3.0, tolerance = 1e-6;
constexpr Real sigma0 = 1024, sigma_min = 1e-12, sigma_max = 1e12;
constexpr Real max_increment = 0.5, c1 = 1e-4;
constexpr int trials = 20;

#include "assembly.h"
#include "mumps.h"
#include "projection.h"
#include "riesz.h"

enum class Method { Algorithm1, Unbordered, Unprojected };
enum Field : unsigned { Phase, U, V, Pressure };

static void setup(LinearImplicitSystem& sys, CouplingMatrix& coupling)
{
    sys.add_variable("phi", FIRST, LAGRANGE);
    sys.add_variable("u_vel", SECOND, LAGRANGE);
    sys.add_variable("v_vel", SECOND, LAGRANGE);
    sys.add_variable("pres", FIRST, LAGRANGE);
    for (unsigned a = 0; a < 4; ++a)
        for (unsigned b = 0; b < 4; ++b)
            coupling(a,b) = a == b || ((a == U || a == V) != (b == U || b == V));
    sys.get_dof_map()._dof_coupling = &coupling;
    sys.assemble_before_solve = false;
}

static Boundary boundary_values(const MeshBase& mesh, unsigned system)
{
    Boundary bc;
    constexpr Real tol = 1e-10;
    for (const auto* node : mesh.node_ptr_range()) {
        const Real x = (*node)(0), y = (*node)(1);
        if (x > 1-tol && y < tol && node->n_dofs(system, Pressure))
            bc[node->dof_number(system, Pressure, 0)] = 0;
        if (x < tol || x > 1-tol || y < tol || y > 1-tol) {
            const bool inlet = x < tol && y >= 0.7-tol && y <= 0.9+tol;
            const bool outlet = y < tol && x >= 0.7-tol && x <= 0.9+tol;
            bc[node->dof_number(system, U, 0)] = inlet ? 1-100*(y-0.8)*(y-0.8) : 0;
            bc[node->dof_number(system, V, 0)] = outlet ? 100*(x-0.8)*(x-0.8)-1 : 0;
        }
    }
    return bc;
}

static void impose(StateVec& x, const Boundary& bc)
{
    for (const auto& [d, value] : bc) x.set(d, value);
    x.close();
}

// V_i = integral of the P1 nodal basis function. The nonlinear assembly
// uses degree six, while degree five suffices for weights and mass matrices.
static void volume_weights(const MeshBase& mesh, const DofMap& dof, StateVec& weights)
{
    QGauss rule(2, FIFTH);
    auto fe = FEBase::build(2, dof.variable_type(Phase));
    fe->attach_quadrature_rule(&rule);
    const auto& w = fe->get_JxW();
    const auto& basis = fe->get_phi();
    Ids ids;
    DenseVector<Number> local;
    for (const auto* elem : mesh.active_local_element_ptr_range()) {
        dof.dof_indices(elem, ids, Phase);
        fe->reinit(elem);
        local.resize(ids.size());
        local.zero();
        for (unsigned q = 0; q < rule.n_points(); ++q)
            for (std::size_t i = 0; i < ids.size(); ++i)
                local(i) += w[q]*basis[i][q];
        weights.add_vector(local, ids);
    }
    weights.close();
}

struct Evaluation {
    std::unique_ptr<StateVec> raw, active;
    Real lambda = 0, energy = 0, residual = 0, rho = 0, divergence = 0;
    Real minimum = 1, maximum = 0, volume_defect = 0;

    bool converged() const {
        return residual <= tolerance && std::abs(volume_defect) < 1e-10 &&
               std::max(-minimum, maximum-1) < 1e-12;
    }
};

class PipeBend {
    const MeshBase& mesh;
    LinearImplicitSystem& sys;
    const DofMap& dof;
    const Method method;
    const Boundary bc;
    const Riesz metric;
    Ids phase, velocity, pressure;
    std::unique_ptr<StateVec> weights;
    Real area;
    int divergence_rank = 0;

    void assemble_at(const StateVec& x, Real lambda, Real sigma, bool fixed,
                     const StateVec* active, SparseMatrix<Number>* matrix,
                     StateVec& load, Real* energy = nullptr) const {
        assemble(mesh, x, lambda, sigma, bc, fixed, active, dof, Phase, U, V, Pressure,
                 dof.variable_type(Phase), dof.variable_type(U), matrix, load, energy, *weights);
    }

    // Eqs. (25)-(27). Pin only nodes exactly on a bound. In particular,
    // overshoots in the unprojected variant must remain unconstrained.
    Real classify(const StateVec& x, const StateVec& gradient, StateVec& active) const {
        Real sum = 0;
        for (auto i : phase) sum += gradient(i);
        Real lambda = -sum/area;
        auto code = [&](dof_id_type i) {
            const Real r = gradient(i) + lambda*(*weights)(i);
            if (x(i) == 0 && r > 0) return 1;
            if (x(i) == 1 && r < 0) return 2;
            return 0;
        };
        for (int sweep = 0; sweep < 1000; ++sweep) {
            Real g = 0, v = 0;
            for (auto i : phase) {
                const int bound = code(i);
                active.set(i, bound);
                if (!bound) {
                    g += gradient(i);
                    v += (*weights)(i);
                }
            }
            active.close();
            if (v == 0) return lambda;
            lambda = -g/v;
            if (std::all_of(phase.begin(), phase.end(), [&](auto i) {
                    return code(i) == active(i);
                })) return lambda;
        }
        throw std::runtime_error("Active sets did not stabilize");
    }

    Evaluation evaluate(const StateVec& x) const {
        Evaluation state;
        state.raw = x.zero_clone();
        state.active = x.zero_clone();
        assemble_at(x, 0, 0, false, nullptr, nullptr, *state.raw, &state.energy);
        state.lambda = classify(x, *state.raw, *state.active);
        std::vector<Number> load;
        state.raw->localize(load);
        StableSum volume;
        for (auto i : phase) {
            load[i] = (*state.active)(i) ? 0.0 : load[i] + state.lambda*(*weights)(i);
            volume.product((*weights)(i), x(i));
            state.minimum = std::min(state.minimum, x(i));
            state.maximum = std::max(state.maximum, x(i));
        }
        state.volume_defect = volume.value() - beta*area;
        const auto r = metric.squared(load);
        const Real a = std::sqrt(r[0]), b = std::sqrt(r[1]), c = std::sqrt(r[2]);
        state.divergence = c;
        state.residual = std::max({a,b,c});                // (49), stopping
        state.rho = std::sqrt(a*a + b*b + c*c);            // (41), acceptance
        if (!std::isfinite(state.energy) || !std::isfinite(state.rho))
            throw std::runtime_error("Nonfinite energy or residual");
        return state;
    }

    void initialize(StateVec& x) const {
        // Sixteen disks in the unit square. Project and blend 0.1% of the
        // uniform feasible density into the seed, as in the paired experiment.
        for (const auto* node : mesh.node_ptr_range()) {
            if (!node->n_dofs(sys.number(), Phase)) continue;
            const Real dx = std::fmod((*node)(0), 0.25) - 0.125;
            const Real dy = std::fmod((*node)(1), 0.25) - 0.125;
            x.set(node->dof_number(sys.number(), Phase, 0), dx*dx+dy*dy < 0.12*0.12 ? 0 : 1);
        }
        x.close();
        project(x, phase, *weights, beta*area);
        for (auto i : phase) x.set(i, 0.999*x(i) + 0.001*beta);
        impose(x, bc);

        // One fixed-phase Stokes solve, before timing the Newton iteration.
        assemble_at(x, 0, 0, true, nullptr, sys.matrix, *sys.rhs);
        sys.rhs->scale(-1);
        sys.rhs->close();
        Mumps stokes;
        stokes.solve(*sys.matrix, *sys.solution, *sys.rhs);
        x.add(1.0, *sys.solution);
        impose(x, bc);
    }

    // Form the model defect relative to the current load. Subtracting
    // sigma*D*step recovers the unregularized prediction in (45).
    Real model_ratio(const StateVec& step, const StateVec& border,
                     Real delta_lambda, Real subtract_sigma) const {
        auto error = step.zero_clone();
        sys.matrix->vector_mult(*error, step);
        error->add(delta_lambda, border);
        error->add(-1.0, *sys.rhs);
        error->close();
        std::vector<Number> e, rhs;
        error->localize(e);
        sys.rhs->localize(rhs);
        for (auto i : phase) e[i] -= subtract_sigma * border(i) * step(i);
        auto norm = [&](const auto& load) {
            const auto r = metric.squared(load);
            return std::sqrt(r[0]+r[1]+r[2]);
        };
        return norm(e)/std::max(norm(rhs), 1e-30);
    }

    // One symmetric factorization supplies both right-hand sides in (29)
    // and the inertia for (38). False skips backtracking and keeps the state.
    bool direction(const StateVec& x, const Evaluation& current, Real sigma,
                   Real forcing, Mumps& solver, StateVec& d, StateVec& border) const {
        assemble_at(x, current.lambda, sigma, false, current.active.get(), sys.matrix, *sys.rhs);
        sys.rhs->scale(-1);
        sys.rhs->close();
        bool any_free = false;
        for (auto i : phase) {
            if ((*current.active)(i)) continue;
            border.set(i, (*weights)(i));
            any_free = true;
        }
        border.close();
        if (!any_free) {
            solver.solve(*sys.matrix, d, *sys.rhs);        // (32)
            return model_ratio(d, border, 0, 0) <= forcing;
        }

        auto w = d.zero_clone();
        solver.solve(*sys.matrix, d, *sys.rhs, &border, w.get());
        Real numerator = 0, denominator = 0, vv = 0, ww = 0;
        for (auto i : phase) {
            numerator += border(i)*d(i);
            denominator += border(i)*(*w)(i);
            vv += border(i)*border(i);
            ww += (*w)(i)*(*w)(i);
        }
        if (!std::isfinite(numerator) || !std::isfinite(denominator) ||
            std::abs(denominator) <= 100*std::numeric_limits<Real>::epsilon()*std::sqrt(vv*ww))
            return false;

        const Real delta = method == Method::Unbordered ? 0.0 : numerator/denominator;
        d.add(-delta, *w);                                 // (30)
        d.close();
        Real tangency = 0;
        for (auto i : phase) tangency += border(i)*d(i);
        if (method != Method::Unbordered && std::abs(tangency) > 1e-12*area) return false;
        if (!(model_ratio(d, border, delta, 0) <= forcing)) return false;

        // The scalar Schur complement is -denominator. All three methods
        // use the same bordered curvature test, even in the unbordered ablation.
        const int negatives = solver.negative_pivots() + (denominator > 0);
        if (negatives < divergence_rank+1)
            throw std::runtime_error("Invalid inertia for the bordered Newton matrix");
        return negatives == divergence_rank+1;
    }

    // Undo the pressure term in the momentum residual to obtain grad_U J.
    std::unique_ptr<StateVec> energy_gradient(const StateVec& x, const Evaluation& state) const {
        auto pressure_only = x.zero_clone(), action = x.zero_clone();
        for (auto i : pressure) pressure_only->set(i, x(i));
        pressure_only->close();
        sys.matrix->vector_mult(*action, *pressure_only);
        auto gradient = state.raw->clone();
        for (auto i : velocity) gradient->set(i, (*state.raw)(i) - (*action)(i));
        gradient->close();
        return gradient;
    }

    bool accept(const StateVec& x, const Evaluation& current, const StateVec& trial,
                const Evaluation& next, const StateVec& gradient, Real s) const {
        Real slope = 0;
        for (auto i : phase) slope += gradient(i)*(trial(i)-x(i));
        for (auto i : velocity) slope += gradient(i)*(trial(i)-x(i));
        const Real margin = 20*std::numeric_limits<Real>::epsilon() *
                            std::max(1.0, std::abs(current.energy));
        const bool energy_test = slope < 0 && next.energy < current.energy - margin &&
            next.energy <= current.energy + c1*slope &&
            next.divergence <= std::max(1e-10, 1.05*current.divergence) &&
            next.rho <= 10*current.rho;
        return energy_test || next.rho <= (1-c1*s)*current.rho;  // (43)-(44)
    }

    Real accepted_shift(const StateVec& x, const Evaluation& current,
                        const StateVec& trial, const Evaluation& next,
                        const StateVec& border, Real sigma, Real tau, Real s) const {
        auto step = trial.clone();
        step->add(-1.0, x);
        step->close();
        const Real predicted = 1-model_ratio(*step, border, next.lambda-current.lambda, sigma);
        const Real ratio = next.rho/current.rho;
        Real candidate = sigma;
        if (predicted > 1e-4) {                             // (46)
            const Real gain = (1-ratio)/predicted;
            if (gain >= 0.75 && ratio < 1) candidate = 0.5*sigma;
            else if (gain < 0.25 && predicted >= 0.1) candidate = 2*sigma;
        }
        if (tau >= 0.99 && s >= 0.99 && ratio < 0.25)       // (47)
            candidate = std::min(candidate, sigma*std::max(0.01, ratio));
        return candidate;
    }

    Real iterate(StateVec& x, Evaluation& current, Mumps& solver, Real sigma,
                 Real previous_rho) const {
        auto d = x.zero_clone(), border = x.zero_clone();
        const Real reduction = previous_rho > 0 ? current.rho/previous_rho : 1.0;
        const Real forcing = std::clamp(std::min(0.9*std::pow(reduction,1.5),
                                                 0.1*std::sqrt(current.rho)), 1e-8, 0.05);
        if (!direction(x, current, sigma, forcing, solver, *d, *border))
            return rejected_shift(sigma);

        Real maximum = 0;
        for (auto i : phase) maximum = std::max(maximum, std::abs((*d)(i)));
        const Real tau = maximum > max_increment ? max_increment/maximum : 1.0;
        d->scale(tau);                                     // (39), once per direction
        d->close();
        auto gradient = energy_gradient(x, current);
        Real s = 1;
        for (int l = 0; l < trials; ++l, s *= 0.5) {
            auto trial = x.clone();
            trial->add(s, *d);
            trial->close();
            if (method != Method::Unprojected)
                project(*trial, phase, *weights, beta*area, current.active.get());
            impose(*trial, bc);
            auto next = evaluate(*trial);
            if (!accept(x, current, *trial, next, *gradient, s)) continue;
            const Real candidate = accepted_shift(x, current, *trial, next, *border, sigma, tau, s);
            x = *trial;
            x.close();
            current = std::move(next);
            return candidate;
        }
        return rejected_shift(sigma);
    }

    static Real rejected_shift(Real sigma) {
        if (sigma >= sigma_max)
            throw std::runtime_error("Step rejected at the maximum regularization parameter");
        return 4*sigma;
    }

public:
    PipeBend(const MeshBase& grid, LinearImplicitSystem& system, Method m)
        : mesh(grid), sys(system), dof(sys.get_dof_map()), method(m),
          bc(boundary_values(mesh, sys.number())), metric(mesh, dof, {Phase,U,V,Pressure}, bc),
          weights(sys.solution->zero_clone()) {
        dof.local_variable_indices(phase, Phase);
        dof.local_variable_indices(pressure, Pressure);
        dof.local_variable_indices(velocity, U);
        Ids vertical;
        dof.local_variable_indices(vertical, V);
        velocity.insert(velocity.end(), vertical.begin(), vertical.end());
        for (auto i : pressure) if (!bc.count(i)) ++divergence_rank;
        volume_weights(mesh, dof, *weights);
        StableSum sum;
        for (auto i : phase) sum.add((*weights)(i));
        area = sum.value();
        if (std::abs(area-1) > 1e-12) throw std::runtime_error("Unexpected mesh area");
    }

    bool run(int limit, const std::filesystem::path& path) const {
        std::filesystem::create_directories(path.parent_path());
        auto x = sys.solution->zero_clone();
        initialize(*x);
        Mumps solver;
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(path);
        out << "k,elapsed_s,residual,energy,phi_min,phi_max,volume_defect\n"
            << std::setprecision(17);
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        auto current = evaluate(*x);
        Real sigma = sigma0, previous_rho = 0;
        for (int k = 0; ; ++k) {
            const double seconds = std::chrono::duration<double>(Clock::now()-start).count();
            out << k << ',' << seconds << ',' << current.residual << ',' << current.energy
                << ',' << current.minimum << ',' << current.maximum << ',' << current.volume_defect
                << std::endl;
            std::cout << "k=" << k << "  R=" << current.residual << "  J=" << current.energy
                      << "  sigma=" << sigma << "  t=" << seconds << " s" << std::endl;
            if (current.converged() || k == limit) {
                std::cout << (current.converged() ? "Converged" : "Iteration limit reached")
                          << "  " << path << '\n';
                out.close();
                return current.converged();
            }
            const Real rho = current.rho;
            const Real candidate = iterate(*x, current, solver, sigma, previous_rho);
            previous_rho = rho;
            sigma = std::clamp(candidate, sigma_min, sigma_max);   // (48)
        }
    }
};

static int integer(const std::string& text, int minimum)
{
    std::size_t end;
    const int value = std::stoi(text, &end);
    if (end != text.size() || value < minimum) throw std::invalid_argument("Invalid argument: "+text);
    return value;
}

int main(int argc, char** argv)
{
    try {
        const std::string name = argc > 1 ? argv[1] : "algorithm1";
        if (argc > 4 || (name != "algorithm1" && name != "unbordered" && name != "unprojected")) {
            std::cerr << "Usage: pipe_bend [algorithm1|unbordered|unprojected] [N] [limit]\n";
            return 1;
        }
        const Method method = name == "algorithm1" ? Method::Algorithm1 :
                              name == "unbordered" ? Method::Unbordered : Method::Unprojected;
        const int n = argc > 2 ? integer(argv[2], 8) : 128;
        const int limit = argc > 3 ? integer(argv[3], 0) : 200;
        LibMeshInit init(argc, argv);
        if (init.comm().size() != 1) throw std::runtime_error("Use one MPI rank");
        DistributedMesh mesh(init.comm(), 2);
        MeshTools::Generation::build_square(mesh, n, n, 0, 1, 0, 1, TRI6);
        CouplingMatrix coupling(4);
        EquationSystems systems(mesh);
        auto& sys = systems.add_system<LinearImplicitSystem>("KKT");
        setup(sys, coupling);
        systems.init();
        PipeBend problem(mesh, sys, method);
        const auto path = std::filesystem::path("output") / (name + "_N" + std::to_string(n) + ".csv");
        const bool converged = problem.run(limit, path);
        // The two ablations reach the iteration cap in the paper.
        return !converged && method == Method::Algorithm1 && limit >= 200 ? 2 : 0;
    } catch (const std::exception& error) {
        std::cerr << "pipe_bend: " << error.what() << '\n';
        return 1;
    }
}
