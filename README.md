# optvec overview
optvec is an open-source, header-only C++ library for pricing financial derivatives

Built for speed, optvec uses Eigen vectorization and OpenMP for calibration and pricing across strike-maturity grids. It uses Fang and Oosterlee's COS method to evaluate each model's characteristic function. Currently, the models supported are Black-Scholes, Merton Jump Diffusion, Heston, and Bates, though more will be coming.

# Installation and usage
Eigen is required and OpenMP is for parallelization

First clone the project
```Console
git clone https://github.com/grantdignan/optvec.git
cd optvec
```
Next configure, build, and install using CMake
```Console
cmake -S . -B build
cmake --build build
cmake --install build
```

Then in your CMakeLists.txt find the package and link
```cmake
find_package(optvec)
target_link_libraries(your_project PRIVATE optvec::optvec)
```

To build the calibration example
```Console
cmake -S . -B -DBUILD_EXAMPLES=ON
cmake --build build
```

To price a single call with Black-Scholes
```cpp
// first get the bounds for COS method
double x0 = std::log(s0); // log spot
double tau = 7.0/365.0; // time to maturity
double r = 0.05; // risk-free rate
Eigen::ArrayXd param_arr = {0.2};
double L = 12.0; // cumulant width parameter, 12 is usually good
auto [a, b] = optvec::models::black_scholes_bounds_single_maturity(x0, tau, r, param_arr, L);

double strike = 100.0;
double log_strike = std::log(strike);
double N = 128; // number of cosine terms
double call = optvec::single_contract<optvec::models::black_scholes_reg_cf,
  optvec::ComputationType::price, optvec::Right::call>(
    x0,
    tau,
    strike,
    log_strike,
    r,
    N,
    a,
    b,
    param_arr
  );
```
