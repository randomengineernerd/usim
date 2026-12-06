// usim - compensated summation
//
// Neumaier's improvement on Kahan summation. A direct-sum force loop adds N
// terms of wildly different size; naive accumulation loses the small ones. In
// float64 this is the difference between a conservation test passing at 1e-13
// and stalling at 1e-9.
#pragma once

#include <cmath>

namespace usim {

struct CompensatedSum {
    double sum = 0.0;
    double comp = 0.0;

    void add(double v) {
        const double t = sum + v;
        if (std::abs(sum) >= std::abs(v))
            comp += (sum - t) + v;
        else
            comp += (v - t) + sum;
        sum = t;
    }

    double value() const { return sum + comp; }
    void reset() { sum = 0.0; comp = 0.0; }
};

}  // namespace usim
