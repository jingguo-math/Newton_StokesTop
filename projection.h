#pragma once

// Compensated summation is important for the signed volume defect in Figure 2.
class StableSum {
    long double total = 0, correction = 0;
public:
    void add(long double x) {
        const long double t = total + x;
        correction += std::abs(total) >= std::abs(x) ? (total-t)+x : (x-t)+total;
        total = t;
    }
    void product(double a, double b) { add(static_cast<long double>(a)*b); }
    double value() const { return static_cast<double>(total + correction); }
};

// Eqs. (33) and (36). The same shift is applied to all free nodes.
// A null active set gives the initial projection. Codes 1 and 2 pin 0 and 1.
inline void project(StateVec& x, const std::vector<dof_id_type>& phase,
                    const StateVec& weights, Real target, const StateVec* active = nullptr)
{
    struct NodeValue { double x, weight; int code; };
    std::vector<NodeValue> nodes;
    nodes.reserve(phase.size());
    StableSum area;
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    for (auto d : phase) {
        const auto code = active ? static_cast<int>((*active)(d)) : 0;
        if (!std::isfinite(x(d)) || !(weights(d) > 0))
            throw std::runtime_error("Invalid projection input");
        nodes.push_back({x(d), weights(d), code});
        area.add(weights(d));
        if (!code) {
            lo = std::min(lo, -x(d));
            hi = std::max(hi, 1.0 - x(d));
        }
    }
    auto clipped = [](const NodeValue& node, double shift) {
        if (node.code) return node.code == 1 ? 0.0 : 1.0;
        if (shift <= -node.x) return 0.0;
        if (shift >= 1.0 - node.x) return 1.0;
        return std::clamp(node.x + shift, 0.0, 1.0);
    };

    const double tolerance = 8 * std::numeric_limits<double>::epsilon() * area.value();
    double shift = 0;
    for (int it = 0; it <= 128; ++it) {
        StableSum volume, derivative;
        for (const auto& node : nodes) {
            const double y = clipped(node, shift);
            volume.product(node.weight, y);
            if (!node.code && y > 0 && y < 1) derivative.add(node.weight);
        }
        const double error = volume.value() - target;
        if (std::abs(error) <= tolerance) {
            for (std::size_t i = 0; i < nodes.size(); ++i)
                x.set(phase[i], clipped(nodes[i], shift));
            x.close();
            return;
        }
        if (!(lo < hi)) break;
        if (shift < lo || shift > hi) {
            shift = std::clamp(shift, lo, hi);
            continue;
        }
        // Safeguarded Newton step on the monotone scalar volume equation.
        if (error < 0) lo = shift;
        else hi = shift;
        double next = 0.5*lo + 0.5*hi;
        if (derivative.value() > 0) {
            const double candidate = shift - error / derivative.value();
            if (candidate > lo && candidate < hi &&
                std::abs(candidate-shift) <= 0.75*(hi-lo))
                next = candidate;
        }
        if (!(next > lo && next < hi)) break;
        shift = next;
    }
    throw std::runtime_error("Volume projection failed on the current active set");
}
