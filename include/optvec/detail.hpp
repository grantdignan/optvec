#pragma once

#include <vector>
#include <cmath>
#include <numbers>

namespace optvec {
  namespace detail{
    inline double square(double x) {
      return x*x;
    }
    inline double inv_square(double x) {
      return 1/(x*x);
    }
    inline double pdf(double x) {
      return (1/std::sqrt(2*std::numbers::pi_v<double>))*std::exp(-square(x)/2);
    }
    inline double cdf(double x) {
      return 0.5*(1 + std::erf(x/std::sqrt(2)));
    }
    
    // IV solver functions
    inline std::vector<double> init_eval(
      double s0,
      double strike,
      double tau,
      double r,
      double c_mkt
    ) {
      double d_term = std::log(s0/strike) + tau*r;
      double sqrt_tau = std::sqrt(tau);
      double kenrtsrt = strike*std::exp(-r*tau)*sqrt_tau;
      // Brenner-Subrahmanyam ATM Approximation for sigma0
      double sigma0 = (c_mkt/strike)*std::sqrt(tau/(2*std::numbers::pi_v<double>));
      return {d_term, sqrt_tau, kenrtsrt, sigma0};
    }
    inline std::vector<double> process_eval(
      double s0,
      double strike,
      double tau,
      double r,
      double c_mkt,
      double d_term,
      double sqrt_tau,
      double kenrtsrt,
      double sigma0
    ) {
      double sigma0_sq = square(sigma0);
      double d1_0 = (d_term + 0.5*sigma0_sq*tau)/(sigma0*sqrt_tau);
      double d2_0 = d1_0 - sigma0*sqrt_tau;
      double f = s0*cdf(d1_0) - strike*std::exp(-r*tau)*cdf(d2_0) - c_mkt;
      double f_sq = square(f);
      
      double vega = kenrtsrt*pdf(d2_0);
      double vega_sq = square(vega);
      double vomma = vega*d1_0*d2_0/sigma0;
      double ultima = -vega*(d1_0*d2_0*(1 - d1_0*d2_0) + square(d1_0) + square(d2_0))/sigma0_sq;
      
      double sigma = sigma0 - (6*f*vega_sq - 3*f_sq*vomma)
        /(6*vega*vega_sq - 6*f*vega*vomma + f_sq*ultima);
      double d1 = (d_term + 0.5*square(sigma)*tau)/(sigma*sqrt_tau);
      double d2 = d1 - sigma*sqrt_tau;

      if (!(sigma > 0)) sigma = 0.5*sigma0;
      return {sigma, s0*cdf(d1) - strike*std::exp(-r*tau)*cdf(d2) - c_mkt};
    }
  }
}
