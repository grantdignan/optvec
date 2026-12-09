#pragma once

#include "detail.hpp"

#include <complex>
#include <utility>
#include <cmath>

#include <Eigen/Dense>

namespace optvec {
  namespace models {
    inline Eigen::ArrayXcd mjd_reg_cf(
      const Eigen::ArrayXcd& u,
      double x0,
      double tau,
      double r,
      const Eigen::ArrayXd& param_arr
    ) {
      const double sigma = param_arr(0);
      const double lambda = param_arr(1);
      const double muj = param_arr(2);
      const double sigmaj = param_arr(3);
      const std::complex<double> i(0.0, 1.0);
      const Eigen::ArrayXcd u_complex = u.cast<std::complex<double>>();

      const double sigma_sq = detail::square(sigma);
      const double sigmaj_sq = detail::square(sigmaj);
      const Eigen::ArrayXcd u_sq = u_complex.square();
      const Eigen::ArrayXcd drift = tau*i*u_complex*(r - 0.5*sigma_sq
        - lambda*(std::exp(muj + 0.5*sigmaj_sq) - 1));
      const Eigen::ArrayXcd psi1 = -0.5*sigma_sq*u_sq*tau;
      const Eigen::ArrayXcd psi2 = lambda*tau*((i*muj*u_complex - 0.5*sigmaj_sq*u_sq).exp() - 1);

      return (i*u_complex*x0 + drift + psi1 + psi2).exp();
    }

    inline std::pair<double, double> mjd_bounds_single_maturity(
      double x0,
      double tau,
      double r,
      const Eigen::ArrayXd& param_arr,
      const double L = 12.0
    ) {
      const double sigma = param_arr(0);
      const double lambda = param_arr(1);
      const double muj = param_arr(2);
      const double sigmaj = param_arr(3);

      const double sigma_sq = detail::square(sigma);
      const double sigmaj_sq = detail::square(sigmaj);
      const double c1 = x0 + tau*(r - 0.5*sigma_sq - lambda*(std::exp(muj + 0.5*sigmaj_sq) - 1));
      const double c2 = tau*(sigma_sq - lambda*(sigmaj_sq + detail::square(muj)));

      return {c1 - L*std::sqrt(std::abs(c2)), c1 + L*std::sqrt(std::abs(c2))};
    }
    
    inline std::pair<Eigen::ArrayXd, Eigen::ArrayXd> mjd_bounds_multi_maturity(
      double x0,
      const Eigen::ArrayXd& tau,
      double r,
      const Eigen::ArrayXd& param_arr,
      double L = 12.0
    ) {
      const double sigma = param_arr(0);
      const double lambda = param_arr(1);
      const double muj = param_arr(2);
      const double sigmaj = param_arr(3);

      const double sigma_sq = detail::square(sigma);
      const double sigmaj_sq = detail::square(sigmaj);
      const Eigen::ArrayXd c1 = x0 + tau*(r - 0.5*sigma_sq
        - lambda*(std::exp(muj + 0.5*sigmaj_sq) - 1));
      const Eigen::ArrayXd c2 = tau*(sigma_sq - lambda*(sigmaj_sq + detail::square(muj)));

      return {c1 - L*(c2.abs()).sqrt(), c1 + L*(c2.abs()).sqrt()};
    }
  }
}
