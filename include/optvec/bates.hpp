#pragma once

#include "detail.hpp"

#include <complex>
#include <utility>
#include <cmath>

#include <Eigen/Dense>

namespace optvec {
  namespace models {
    inline Eigen::ArrayXcd bates_reg_cf(
      const Eigen::ArrayXcd& u,
      double x0,
      double tau,
      double r,
      const Eigen::ArrayXd& param_arr
    ) {
      const double v0 = param_arr(0);
      const double theta = param_arr(1);
      const double kappa = param_arr(2);
      const double sigma = param_arr(3);
      const double rho = param_arr(4);
      const double lambda = param_arr(5);
      const double muj = param_arr(6);
      const double sigmaj = param_arr(7);
      const std::complex<double> i(0.0, 1.0);
      const Eigen::ArrayXcd u_complex = u.cast<std::complex<double>>();

      const double inv_sigma_sq = detail::inv_square(sigma);
      const double sigmaj_sq = detail::square(sigmaj);
      const Eigen::ArrayXcd a = rho*sigma*i*u_complex;
      const Eigen::ArrayXcd d = ((a - kappa).square() + detail::square(sigma)*(i*u_complex
        + u_complex.square())).sqrt();
      const Eigen::ArrayXcd g = (kappa - a - d)/(kappa - a + d);
      const Eigen::ArrayXcd edt = (-d*tau).exp();
      const Eigen::ArrayXcd ge = g*edt;
      const Eigen::ArrayXcd kappa_a_d = kappa - a - d;

      const Eigen::ArrayXcd drift = i*u_complex*tau*(r - lambda*(std::exp(muj + 0.5*sigmaj_sq) - 1));
      const Eigen::ArrayXcd C = drift + theta*kappa*inv_sigma_sq*(-2*((1-ge)/(1-g)).log()
        + tau*kappa_a_d);
      const Eigen::ArrayXcd D = inv_sigma_sq*kappa_a_d*(1 - edt)/(1 - ge);
      const Eigen::ArrayXcd jump = lambda*tau*((i*muj*u_complex
        - 0.5*sigmaj_sq*u_complex.square()).exp() - 1);

      return (i*u_complex*x0 + C + D*v0 + jump).exp();
    }

    inline Eigen::ArrayXcd bates_vega_cf(
      const Eigen::ArrayXd& u,
      double x0,
      double tau,
      double r,
      const Eigen::ArrayXd& param_arr
    ) {
      const double v0 = param_arr(0);
      const double theta = param_arr(1);
      const double kappa = param_arr(2);
      const double sigma = param_arr(3);
      const double rho = param_arr(4);
      const double lambda = param_arr(5);
      const double muj = param_arr(6);
      const double sigmaj = param_arr(7);
      const std::complex<double> i(0.0, 1.0);
      const Eigen::ArrayXcd u_complex = u.cast<std::complex<double>>();

      const double inv_sigma_sq = detail::inv_square(sigma);
      const double sigmaj_sq = detail::square(sigmaj);
      const Eigen::ArrayXcd a = rho*sigma*i*u_complex;
      const Eigen::ArrayXcd d = ((a - kappa).square() + detail::square(sigma)*(i*u_complex
        + u_complex.square())).sqrt();
      const Eigen::ArrayXcd g = (kappa - a - d)/(kappa - a + d);
      const Eigen::ArrayXcd edt = (-d*tau).exp();
      const Eigen::ArrayXcd ge = g*edt;
      const Eigen::ArrayXcd kappa_a_d = kappa - a - d;

      const Eigen::ArrayXcd drift = i*u_complex*tau*(r - lambda*(std::exp(muj + 0.5*sigmaj_sq) - 1));
      const Eigen::ArrayXcd C = drift + theta*kappa*inv_sigma_sq*(-2*((1-ge)/(1-g)).log()
        + tau*kappa_a_d);
      const Eigen::ArrayXcd D = inv_sigma_sq*kappa_a_d*(1 - edt)/(1 - ge);
      const Eigen::ArrayXcd jump = lambda*tau*((i*muj*u_complex
        - 0.5*sigmaj_sq*u_complex.square()).exp() - 1);

      return 2*D*std::sqrt(v0)*(i*u_complex*x0 + C + D*v0 + jump).exp();
    }

    inline std::pair<double, double> bates_bounds_single_maturity(
      double x0,
      double tau,
      double r,
      const Eigen::ArrayXd& param_arr,
      const double L = 12.0
    ) {
      const double v0 = param_arr(0);
      const double theta = param_arr(1);
      const double kappa = param_arr(2);
      const double sigma = param_arr(3);
      const double rho = param_arr(4);
      const double lambda = param_arr(5);
      const double muj = param_arr(6);
      const double sigmaj = param_arr(7);

      const double sigma_sq = detail::square(sigma);
      const double kappa_sq = detail::square(kappa);
      const double a = rho*sigma/kappa - 1 - sigma_sq/(4*kappa_sq);
      const double b = sigma_sq/(2*kappa_sq) - rho*sigma/kappa;
      const double c = -sigma_sq/(4*kappa_sq);
      const double etk = std::exp(tau*kappa);
      const double etk_inv = 1/etk;
      const double du = -(1 - etk_inv)/(2*kappa);
      const double duu = etk_inv*(a*(etk - 1)/kappa + b*tau + c*(1 - etk_inv)/kappa);
      const double cu = r*tau - 0.5*theta*(tau + (etk_inv - 1)/kappa);
      const double cuu = theta*(a*(tau - (1 - etk_inv)/kappa) + (b/kappa)*(1 - etk_inv*(kappa*tau + 1))
        + (c/kappa)*(1 - etk_inv - 0.5*(1 - std::exp(-2*tau*kappa))));
      const double mjdu = lambda*tau*muj;
      const double mjduu = -lambda*tau*(detail::square(sigmaj) + detail::square(muj));
      const double c1 = x0 + cu + v0*du + mjdu;
      const double c2 = -(cuu + v0*duu) + mjduu;

      return {c1 - L*std::sqrt(std::abs(c2)), c1 + L*std::sqrt(std::abs(c2))};
    }
    
    inline std::pair<Eigen::ArrayXd, Eigen::ArrayXd> bates_bounds_multi_maturity(
      double x0,
      const Eigen::ArrayXd& tau,
      double r,
      const Eigen::ArrayXd& param_arr,
      double L = 12.0
    ) {
      const double v0 = param_arr(0);
      const double theta = param_arr(1);
      const double kappa = param_arr(2);
      const double sigma = param_arr(3);
      const double rho = param_arr(4);
      const double lambda = param_arr(5);
      const double muj = param_arr(6);
      const double sigmaj = param_arr(7);

      const double sigma_sq = detail::square(sigma);
      const double kappa_sq = detail::square(kappa);
      const double a = rho*sigma/kappa - 1 - sigma_sq/(4*kappa_sq);
      const double b = sigma_sq/(2*kappa_sq) - rho*sigma/kappa;
      const double c = -sigma_sq/(4*kappa_sq);
      const Eigen::ArrayXd etk = (tau*kappa).exp();
      const Eigen::ArrayXd etk_inv = etk.inverse();
      const Eigen::ArrayXd du = -(1 - etk_inv)/(2*kappa);
      const Eigen::ArrayXd  duu = etk_inv*(a*(etk - 1)/kappa + b*tau + c*(1 - etk_inv)/kappa);
      const Eigen::ArrayXd  cu = r*tau - 0.5*theta*(tau + (etk_inv - 1)/kappa);
      const Eigen::ArrayXd  cuu = theta*(a*(tau - (1 - etk_inv)/kappa) + (b/kappa)*(1 - etk_inv*(kappa*tau + 1))
        + (c/kappa)*(1 - etk_inv - 0.5*(1 - (-2*tau*kappa).exp())));
      const Eigen::ArrayXd mjdu = lambda*tau*muj;
      const Eigen::ArrayXd mjduu = -lambda*tau*(detail::square(sigmaj) + detail::square(muj));
      const Eigen::ArrayXd c1 = x0 + cu + v0*du + mjdu;
      const Eigen::ArrayXd c2 = -(cuu + v0*duu) + mjduu;

      return {c1 - L*(c2.abs()).sqrt(), c1 + L*(c2.abs()).sqrt()};
    }
  }
}
