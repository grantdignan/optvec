#include <iostream>
#include <string>
#include <cmath>
#include <vector>
#include <cstdio>
#include <limits>
#include <fstream>
#include <sstream>

#include <optvec/cospricing.hpp>
#include <optvec/heston.hpp>
#include <Eigen/Dense>
#include <ceres/ceres.h>

struct ResidualFunctor {
  double x0_;
  Eigen::ArrayXd tau_arr_;
  Eigen::ArrayXd strike_arr_;
  Eigen::ArrayXd log_strike_arr_;
  double r_;
  Eigen::Index N_;
  double L_;
  Eigen::ArrayXXd c_mkt_;

  ResidualFunctor(double x0, Eigen::ArrayXd tau_arr, Eigen::ArrayXd strike_arr,
    Eigen::ArrayXd log_strike_arr, double r, Eigen::Index N, double L,
    Eigen::ArrayXXd c_mkt)
    : x0_(x0), tau_arr_(tau_arr), strike_arr_(strike_arr), log_strike_arr_(log_strike_arr), r_(r),
    N_(N), L_(L), c_mkt_(c_mkt) {}

  bool operator()(const double* const params, double* residual) const {
    Eigen::Map<const Eigen::ArrayXd> param_arr(params, 5);
    std::pair<Eigen::ArrayXd, Eigen::ArrayXd> bound_pair = optvec::models::heston_bounds_multi_maturity(
      x0_, tau_arr_, r_, param_arr, L_);
    Eigen::ArrayXXd c_model =  optvec::multiStrikeMultiMaturity<optvec::models::heston_reg_cf,
      optvec::ComputationType::price, optvec::Right::call>(x0_, tau_arr_, strike_arr_, log_strike_arr_,
      r_, N_, bound_pair.first, bound_pair.second, param_arr);
    Eigen::Map<Eigen::ArrayXXd>(residual, c_mkt_.rows(), c_mkt_.cols())
      = (c_mkt_ - c_model).unaryExpr([](double x) { return (std::isnan(x) ? 0.0 : x); });
    return true;
  }
};

int main() {
  // Pull data
  std::vector<double> matBuffer;
  std::vector<double> tauVec;
  std::vector<double> strikeVec;

  std::string line;
  std::string cell;
  std::size_t last;
  
  std::ifstream file("tests/data.csv");
  std::getline(file, line);
  std::stringstream ss(line);
  std::getline(ss, cell, ',');
  while (std::getline(ss, cell, ',')) {
    strikeVec.push_back(std::stod(cell));
  }
  
  while (std::getline(file, line)) {
    std::stringstream ss(line);
    std::getline(ss, cell, ',');
    tauVec.push_back(std::stod(cell));
    while (std::getline(ss, cell, ',')) {
      if (cell.empty()) {
        matBuffer.push_back(std::numeric_limits<double>::quiet_NaN());
      } else {
        matBuffer.push_back(std::stod(cell));
      }
    }
  }
  file.close();
  
  int rows = static_cast<int>(tauVec.size());
  int cols = static_cast<int>(strikeVec.size());
  
  Eigen::Map<Eigen::Array<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> c_mkt(matBuffer.data(), rows, cols);
  Eigen::Map<Eigen::ArrayXd> tau_arr(tauVec.data(), tauVec.size());
  Eigen::Map<Eigen::ArrayXd> strike_arr(strikeVec.data(), strikeVec.size());
  Eigen::ArrayXd log_strike_arr = strike_arr.log();

  double params[] = {0.04, 0.04, 2.0, 0.8, -0.7};
  ceres::Problem problem;
  ceres::CostFunction* cost_function = new ceres::NumericDiffCostFunction<ResidualFunctor, ceres::CENTRAL,
    ceres::DYNAMIC,5>
    (new ResidualFunctor(std::log(7297.07), tau_arr, strike_arr, log_strike_arr, 0.05, 256, 12.0, c_mkt),
     ceres::TAKE_OWNERSHIP, c_mkt.size());
  problem.AddResidualBlock(cost_function, nullptr, params);

  // v0
  problem.SetParameterLowerBound(params, 0, 1e-3);
  problem.SetParameterUpperBound(params, 0, 0.5);
  // theta
  problem.SetParameterLowerBound(params, 1, 1e-2);
  problem.SetParameterUpperBound(params, 1, 0.5);
  // kappa
  problem.SetParameterLowerBound(params, 2, 0.5);
  problem.SetParameterUpperBound(params, 2, 20.0);
  // sigma
  problem.SetParameterLowerBound(params, 3, 0.3);
  problem.SetParameterUpperBound(params, 3, 5.0);
  // rho
  problem.SetParameterLowerBound(params, 4, -0.999);
  problem.SetParameterUpperBound(params, 4, -0.2);

  ceres::Solver::Options options;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  std::cout << summary.BriefReport() << "\n";
  for (int i = 0; i < 5; ++i) {
    std::cout << params[i] << "\n";
  }
}
