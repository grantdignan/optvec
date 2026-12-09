#pragma once

#include "detail.hpp"

#include <complex>
#include <utility>
#include <cmath>

#include <Eigen/Dense>

namespace optvec {
  namespace models {
    inline Eigen::ArrayXcd black_scholes_reg_cf(
      const Eigen::ArrayXcd& u,
      double x0,
      double tau,
      double r,
      const Eigen::ArrayXd& param_arr
    ) {
      const double sigma = param_arr(0);
      const std::complex<double> i(0.0, 1.0);
      const Eigen::ArrayXcd u_complex = u.cast<std::complex<double>>();

      const double sigma_sq = detail::square(sigma);
      const Eigen::ArrayXcd psi1 = tau*i*u_complex*(r - 0.5*sigma_sq);
      const Eigen::ArrayXcd psi2 = -0.5*sigma_sq*u_complex.square()*tau;

      return (i*u_complex*x0 + psi1 + psi2).exp();
    }

    inline std::pair<double, double> black_scholes_bounds_single_maturity(
      double x0,
      double tau,
      double r,
      const Eigen::ArrayXd& param_arr,
      double L = 12.0
    ) {
      const double sigma = param_arr(0);

      const double sigma_sq = detail::square(sigma);
      const double c1 = x0 + tau*(r - 0.5*sigma_sq);
      const double c2 = tau*sigma_sq;

      return {c1 - L*std::sqrt(std::abs(c2)), c1 + L*std::sqrt(std::abs(c2))};
    }
    
    inline std::pair<Eigen::ArrayXd, Eigen::ArrayXd> black_scholes_bounds_multi_maturity(
      double x0,
      const Eigen::ArrayXd& tau,
      double r,
      const Eigen::ArrayXd& param_arr,
      double L = 12.0
    ) {
      const double sigma = param_arr(0);

      const double sigma_sq = detail::square(sigma);
      const Eigen::ArrayXd c1 = x0 + tau*(r - 0.5*sigma_sq);
      const Eigen::ArrayXd c2 = tau*sigma_sq;

      return {c1 - L*(c2.abs()).sqrt(), c1 + L*(c2.abs()).sqrt()};
    }
  }
}
