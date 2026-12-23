#pragma once

#include <cmath>

namespace nlo_torch_dis {

// Same branches and sigmoid mixing as BK _active_bk_alpha_s, with
// width 0.25 in ln(mu), thresholds 1.4/4.18 GeV, and the original scales.
template <typename scalar_t>
__device__ __forceinline__ scalar_t active_nf_alpha_s(scalar_t mu2) {
    constexpr double pi = 3.14159265358979323846;
    constexpr double infrared_constant = 7.3497184199443257;
    constexpr double lambda3 = 0.14579305993907796;
    constexpr double lambda4 = 0.11982520378140203;
    constexpr double lambda5 = 0.087839322614690948;
    const scalar_t a3 = scalar_t(1) / (scalar_t(27 / (12 * pi))
        * log(mu2 / scalar_t(lambda3 * lambda3) + scalar_t(infrared_constant)));
    const scalar_t a4 = scalar_t(1) / (scalar_t(25 / (12 * pi))
        * log(mu2 / scalar_t(lambda4 * lambda4) + scalar_t(infrared_constant)));
    const scalar_t a5 = scalar_t(1) / (scalar_t(23 / (12 * pi))
        * log(mu2 / scalar_t(lambda5 * lambda5) + scalar_t(infrared_constant)));
    const scalar_t log_mu = scalar_t(0.5) * log(mu2);
    const scalar_t charm = scalar_t(1) / (scalar_t(1)
        + exp(-(log_mu - log(scalar_t(1.4))) / scalar_t(0.25)));
    const scalar_t bottom = scalar_t(1) / (scalar_t(1)
        + exp(-(log_mu - log(scalar_t(4.18))) / scalar_t(0.25)));
    const scalar_t light = (scalar_t(1) - charm) * a3 + charm * a4;
    return (scalar_t(1) - bottom) * light + bottom * a5;
}

}  // namespace nlo_torch_dis
