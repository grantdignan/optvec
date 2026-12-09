#pragma once

#include <complex>
#include <numbers>
#include <cmath>
#include <algorithm>

#include <Eigen/Dense>
#include <omp.h>

namespace optvec {
  enum class ComputationType {price, greek};
  enum class Right {call, put};
  enum class Greek {delta, gamma, none};

  // Payoff coefficients
  // Call -> v_k = ∫(e^y-strike)cos(u_k(y-a))dy    Put -> v_k = ∫(strike-e^y)cos(u_k(y-a))dy
  template<Right right>
  Eigen::ArrayXd payoff_single_contract(
    double strike,
    double log_strike,
    double a,
    double b,
    const Eigen::ArrayXd& u
  ) {
    if constexpr(right == Right::call) {
      double c = std::max(a, log_strike); // Lower integration limit to ensure positive payoff c = max(lnk, a)
      double expc = std::exp(c);
      double expb = std::exp(b);
      Eigen::ArrayXd alt_sign = Eigen::ArrayXd::Ones(u.size());
      alt_sign(Eigen::seq(1, u.size() - 1, 2)) = -1.0;
      Eigen::ArrayXd expb_alt_sign = expb * alt_sign;
      Eigen::ArrayXd uc_minus_a = u*(c - a);
      Eigen::ArrayXd sin_term = uc_minus_a.sin();
      auto cos_term = uc_minus_a.cos();

      auto i1 = ((sin_term*u + cos_term)*-expc + expb_alt_sign)
        /(1.0 + u.square());
      auto i2 = sin_term / u;
      Eigen::ArrayXd v = i2*strike + i1;
      v(0) = expb - expc - strike*(b - c);
      
      return v;
    } else {      
      double c = std::min(b, log_strike); // Upper integration limit to ensure positive payoff c = min(lnk, b)
      double expc = std::exp(c);
      double expa = std::exp(a);

      Eigen::ArrayXd uc_minus_a = u*(c - a);
      Eigen::ArrayXd sin_term = uc_minus_a.sin();
      auto cos_term = uc_minus_a.cos();
      auto i1 = ((cos_term + u*sin_term)*expc - expa)/(1.0 + u.square());
      auto i2 = sin_term / u;
      Eigen::ArrayXd v = i2*strike - i1;
      v(0) = expa - expc + strike*(c - a);

      return v;
    }
  }

  template<Right right>
  Eigen::ArrayXXd payoff_multi_strike(
    const Eigen::ArrayXd& strike_arr,
    const Eigen::ArrayXd& log_strike_arr,
    double a,
    double b,
    const Eigen::ArrayXd& u
  ) {
    if constexpr (right == Right::call) {
      Eigen::ArrayXd c = log_strike_arr.max(a);
      Eigen::ArrayXd expc = c.exp();
      double expb = std::exp(b);

      Eigen::ArrayXd alt_sign = Eigen::ArrayXd::Ones(u.size());
      alt_sign(Eigen::seq(1, u.size() - 1, 2)) = -1.0;
      Eigen::ArrayXd expb_alt_sign = expb*alt_sign;
      Eigen::ArrayXXd uc_minus_a = (u.matrix()*(c - a).matrix().transpose()).array();
      Eigen::ArrayXXd sin_term = uc_minus_a.sin();
      auto cos_term = uc_minus_a.cos();
      auto i1 = (((sin_term.colwise()*u + cos_term).rowwise()*(-expc.transpose())).colwise()
        + expb_alt_sign).colwise()
        /(1.0 + u.square());
      auto i2 = sin_term.colwise() / u;
      Eigen::ArrayXXd v = i2.rowwise()*strike_arr.transpose() + i1;
      v.row(0) = (expb - expc - strike_arr*(b - c)).transpose();

      return v;
    } else {
      Eigen::ArrayXd c = log_strike_arr.min(b);
      Eigen::ArrayXd expc = c.exp();
      double expa = std::exp(a);

      Eigen::ArrayXXd uc_minus_a = (u.matrix()*(c - a).matrix().transpose()).array();
      Eigen::ArrayXXd sin_term = uc_minus_a.sin();
      auto cos_term = uc_minus_a.cos();
      auto i1 = ((sin_term.colwise()*u + cos_term).rowwise()*expc.transpose() - expa).colwise()
        /(1.0 + u.square());
      auto i2 = sin_term.colwise() / u;
      Eigen::ArrayXXd v = i2.rowwise()*strike_arr.transpose() - i1;
      v.row(0) = (expa - expc + strike_arr*(c - a)).transpose();

      return v;
    }
  }

  template<auto cf, ComputationType type, Greek greek>
  Eigen::ArrayXd charfun_factor(
    double x0,
    double tau,
    double r,
    double a,
    double b,
    double l,
    const Eigen::ArrayXd& u,
    const Eigen::ArrayXd& param_arr
  ) {
    Eigen::ArrayXcd phi = cf(u, x0, tau, r, param_arr);
    phi(0) = std::complex<double>(1.0, 0.0);
    Eigen::ArrayXd minus_ua = -a*u;
    
    if constexpr (type == ComputationType::price) {
      // Re[ϕe^(-iua)] = Re[ϕ]cos(-ua)+Im[ϕ]sin(-ua)
      Eigen::ArrayXd a_k = 2*(phi.real()*minus_ua.cos() - phi.imag()*minus_ua.sin())/l;
      a_k(0) *= 0.5;

      return a_k;
    } else if constexpr (type == ComputationType::greek && greek == Greek::delta) {
      // Re[iuϕe^(-iua)] = u(-Re[ϕ]sin(-ua)-Im[ϕ]cos(-ua))
      Eigen::ArrayXd a_k = 2*u*(-phi.real()*minus_ua.sin() - phi.imag()*minus_ua.cos())/l;
      a_k(0) *= 0.5;

      return a_k;
    } else if constexpr (type == ComputationType::greek && greek == Greek::gamma) {
      // Re[ϕe^(-iua)(-iu+(iu)^2)] = u(cos(-ua)(Im[ϕ]-uRe[ϕ]) + sin(-ua)(Re[ϕ]+uIm[ϕ]))
      Eigen::ArrayXd a_k = 2*u*(minus_ua.cos()*(phi.imag() - u*phi.real())
        + minus_ua.sin()*(phi.real() + u*phi.imag()))/l;
      a_k(0) *= 0.5;

      return a_k;
    } else {
      static_assert(!(type == ComputationType::price && greek != Greek::none) &&
        !(type == ComputationType::greek && greek == Greek::none),
        "Invalid ComputationType and Greek combination"
      );
    }
  }

  template<auto cf, ComputationType type, Right right, Greek greek = Greek::none>
  double single_contract(
    double x0,
    double tau,
    double strike,
    double log_strike,
    double r,
    const Eigen::Index& N,
    double a,
    double b,
    const Eigen::ArrayXd& param_arr
  ) {
    double l = b - a;
    Eigen::ArrayXd k = Eigen::ArrayXd::LinSpaced(N, 0, N-1);
    Eigen::ArrayXd u = k*std::numbers::pi_v<double>/l;

    static_assert(!(type == ComputationType::price && greek != Greek::none) &&
      !(type == ComputationType::greek && greek == Greek::none),
      "Invalid ComputationType and Greek combination"
    );

    Eigen::ArrayXd v = payoff_single_contract<right>(strike, log_strike, a, b, u);
    Eigen::ArrayXd a_k = charfun_factor<cf, type, greek>(x0, tau, r, a, b, l, u, param_arr);

    if constexpr (greek == Greek::none) {
      double computation = std::exp(-r*tau)*(v*a_k).sum();
      return computation;
    } else if constexpr (greek == Greek::delta) {
      double computation = std::exp(-r*tau)*(v*a_k).sum()/std::exp(x0);
      return computation;
    } else {
      double computation = std::exp(-r*tau)*(v*a_k).sum()/std::exp(2*x0);
      return computation;
    }
  }
  
  template<auto cf, ComputationType type, Right right, Greek greek = Greek::none>
  Eigen::ArrayXd single_strike_multi_maturity(
    double x0,
    const Eigen::ArrayXd& tau_arr,
    double strike,
    double log_strike,
    double r,
    const Eigen::Index& N,
    const Eigen::ArrayXd& a_arr,
    const Eigen::ArrayXd& b_arr,
    const Eigen::ArrayXd& param_arr
  ) {
    Eigen::ArrayXd k = Eigen::ArrayXd::LinSpaced(N, 0, N-1);

    static_assert(!(type == ComputationType::price && greek != Greek::none) &&
      !(type == ComputationType::greek && greek == Greek::none),
      "Invalid ComputationType and Greek combination"
    );

    Eigen::Index T = tau_arr.size();
    Eigen::ArrayXd computation(T);
    #pragma omp parallel
    {
      Eigen::ArrayXd u(N);
      Eigen::ArrayXd v(N);
      Eigen::ArrayXd a_k(N);
      double a, b, l;

      #pragma omp for
      for (Eigen::Index t = 0; t < T; ++t) {
        a = a_arr(t);
        b = b_arr(t);
        l = b - a;
        u = k*std::numbers::pi_v<double>/l;

        v = payoff_single_contract<right>(strike, log_strike, a, b, u);
        a_k = charfun_factor<cf, type, greek>(x0, tau_arr(t), r , a, b, l, u, param_arr);

        if constexpr (greek == Greek::none) {
          computation(t) = std::exp(-r*tau_arr(t))*(v*a_k).sum();
        } else if constexpr (greek == Greek::delta) {
          computation(t) = std::exp(-r*tau_arr(t))*(v*a_k).sum()/std::exp(x0);
        } else {
          computation(t) = std::exp(-r*tau_arr(t))*(v*a_k).sum()/std::exp(2*x0);
        }
      }
    }
    return computation;
  }

  template<auto cf, ComputationType type, Right right, Greek greek = Greek::none>
  Eigen::ArrayXd multi_strike_single_maturity(
    double x0,
    double tau,
    const Eigen::ArrayXd& strike_arr,
    const Eigen::ArrayXd& log_strike_arr,
    double r,
    const Eigen::Index& N,
    double a,
    double b,
    const Eigen::ArrayXd& param_arr
  ) {
    double l = b - a;
    Eigen::ArrayXd k = Eigen::ArrayXd::LinSpaced(N, 0, N-1);
    Eigen::ArrayXd u = k*std::numbers::pi_v<double>/l;

    static_assert(!(type == ComputationType::price && greek != Greek::none) &&
      !(type == ComputationType::greek && greek == Greek::none),
      "Invalid ComputationType and Greek combination"
    );

    Eigen::ArrayXXd v = payoff_multi_strike<right>(strike_arr, log_strike_arr, a, b, u);
    Eigen::ArrayXd a_k = charfun_factor<cf, type, greek>(x0, tau, r, a, b, l, u, param_arr);

    if constexpr (greek == Greek::none) {
      Eigen::ArrayXd computation = std::exp(-r*tau)*(v.colwise()*a_k).colwise().sum().transpose();
      return computation;
    } else if constexpr (greek == Greek::delta) {
      Eigen::ArrayXd computation = std::exp(-r*tau)*(v.colwise()*a_k).colwise().sum().transpose()/std::exp(x0);
      return computation;
    } else {
      Eigen::ArrayXd computation = std::exp(-r*tau)*(v.colwise()*a_k).colwise().sum().transpose()/std::exp(2*x0);
      return computation;
    }
  }

  template<auto cf, ComputationType type, Right right, Greek greek = Greek::none>
  Eigen::ArrayXXd multiStrikeMultiMaturity(
    double x0,
    const Eigen::ArrayXd& tau_arr,
    const Eigen::ArrayXd& strike_arr,
    const Eigen::ArrayXd& log_strike_arr,
    double r,
    const Eigen::Index& N,
    const Eigen::ArrayXd& a_arr,
    const Eigen::ArrayXd& b_arr,
    const Eigen::ArrayXd& param_arr
  ) {
    Eigen::ArrayXd k = Eigen::ArrayXd::LinSpaced(N, 0, N-1);

    static_assert(!(type == ComputationType::price && greek != Greek::none) &&
      !(type == ComputationType::greek && greek == Greek::none),
      "Invalid ComputationType and Greek combination"
    );

    Eigen::Index T = tau_arr.size();
    Eigen::Index X = log_strike_arr.size();
    Eigen::ArrayXXd computation(T, X);
    #pragma omp parallel
    {
      Eigen::ArrayXd u(N);
      Eigen::ArrayXXd v(N, X);
      Eigen::ArrayXd a_k(N);
      double a, b, l;

      #pragma omp for
      for (Eigen::Index t = 0; t < T; ++t) {
        a = a_arr(t);
        b = b_arr(t);
        l = b - a;
        u = k*std::numbers::pi_v<double>/l;

        v = payoff_multi_strike<right>(strike_arr, log_strike_arr, a, b, u);
        a_k = charfun_factor<cf, type, greek>(x0, tau_arr(t), r , a, b, l, u, param_arr);

        if constexpr (greek == Greek::none) {
          computation.row(t) = std::exp(-r*tau_arr(t))*(v.colwise()*a_k).colwise().sum();
        } else if constexpr (greek == Greek::delta) {
          computation.row(t) = std::exp(-r*tau_arr(t))*(v.colwise()*a_k).colwise().sum()/std::exp(x0);
        } else {
          computation.row(t) = std::exp(-r*tau_arr(t))*(v.colwise()*a_k).colwise().sum()/std::exp(2*x0);
        }
      }
    }
    return computation;
  }
}
