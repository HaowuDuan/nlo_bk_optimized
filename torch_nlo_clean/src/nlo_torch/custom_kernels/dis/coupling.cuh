#pragma once

#include <cmath>

namespace nlo_torch_dis {

// Same scales and hard thresholds as CPU mc_1p40/nlodis.cpp. The constants
// follow alpha_s(91.2 GeV)=0.118, alpha_s(0)=0.7 and matching at 1.4/4.18 GeV.
template <typename scalar_t>
__device__ __forceinline__ scalar_t active_nf_alpha_s(scalar_t mu2) {
    constexpr double pi = 3.14159265358979323846;
    constexpr double infrared_constant = 7.3497184199443257;
    constexpr double lambda3 = 0.14579305993907796;
    constexpr double lambda4 = 0.11982520378140203;
    constexpr double lambda5 = 0.087839322614690948;
    const int nf = mu2 < scalar_t(1.4 * 1.4) ? 3
        : mu2 < scalar_t(4.18 * 4.18) ? 4 : 5;
    const scalar_t lambda = nf == 3 ? scalar_t(lambda3)
        : nf == 4 ? scalar_t(lambda4) : scalar_t(lambda5);
    const scalar_t beta0 = scalar_t(33 - 2 * nf) / scalar_t(12 * pi);
    return scalar_t(1) / (beta0 * log(mu2 / (lambda * lambda)
        + scalar_t(infrared_constant)));
}

}  // namespace nlo_torch_dis
