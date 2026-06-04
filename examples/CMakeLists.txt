# Basic examples
add_executable(quadrotor_tracking quadrotor_tracking.cpp)
target_link_libraries(quadrotor_tracking LINK_PUBLIC tinympcstatic)

add_executable(quadrotor_hovering quadrotor_hovering.cpp)
target_link_libraries(quadrotor_hovering LINK_PUBLIC tinympcstatic)

add_executable(cartpole_example cartpole_example.cpp)
target_link_libraries(cartpole_example LINK_PUBLIC tinympcstatic)

# Linear constraint example
add_executable(quadrotor_linear_constraints quadrotor_linear_constraints.cpp)
target_link_libraries(quadrotor_linear_constraints LINK_PUBLIC tinympcstatic)

# Time-varying Linear constraint example
add_executable(quadrotor_tv_linear_constraints quadrotor_tv_linear_constraints.cpp)
target_link_libraries(quadrotor_tv_linear_constraints LINK_PUBLIC tinympcstatic)

# Conic example
add_executable(rocket_landing_mpc rocket_landing_mpc.cpp)
target_link_libraries(rocket_landing_mpc LINK_PUBLIC tinympcstatic)

# Codegen examples
add_executable(codegen_random codegen_random.cpp)
target_link_libraries(codegen_random LINK_PUBLIC tinympcstatic)
if(MINGW)
    target_link_libraries(codegen_random LINK_PUBLIC "stdc++fs")
endif(MINGW)

add_executable(codegen_cartpole codegen_cartpole.cpp)
target_link_libraries(codegen_cartpole LINK_PUBLIC tinympcstatic)
if(MINGW)
    target_link_libraries(codegen_cartpole LINK_PUBLIC "stdc++fs")
endif(MINGW)

# NN residual test (synthetic disturbance via fdyn)
add_executable(quadrotor_tracking_disturbance quadrotor_tracking_disturbance.cpp)
target_link_libraries(quadrotor_tracking_disturbance PUBLIC tinympcstatic)

# Unmodeled disturbance test (no NN, no feedforward) — baseline
add_executable(quadrotor_tracking_unmodeled quadrotor_tracking_unmodeled.cpp)
target_link_libraries(quadrotor_tracking_unmodeled PUBLIC tinympcstatic)

# Strong nonlinear disturbance — NN'in gerçek değer rejimi
add_executable(quadrotor_tracking_strong quadrotor_tracking_strong.cpp)
target_link_libraries(quadrotor_tracking_strong PUBLIC tinympcstatic)

# Horizon-aware feedforward — TinyMPC fdyn extension test
add_executable(quadrotor_tracking_horizon_aware quadrotor_tracking_horizon_aware.cpp)
target_link_libraries(quadrotor_tracking_horizon_aware PUBLIC tinympcstatic)

# Real NN integration — ana tez testi
add_executable(quadrotor_tracking_nn quadrotor_tracking_nn.cpp)
target_link_libraries(quadrotor_tracking_nn PUBLIC tinympcstatic)

# DOĞRU kurgu: gerçek plant disturbance ≠ NN feedforward
add_executable(quadrotor_tracking_nn_v2 quadrotor_tracking_nn_v2.cpp)
target_link_libraries(quadrotor_tracking_nn_v2 PUBLIC tinympcstatic)

add_executable(nn_diagnostic nn_diagnostic.cpp)
target_link_libraries(nn_diagnostic PUBLIC tinympcstatic)

add_executable(nn_verify nn_verify.cpp)
target_link_libraries(nn_verify PUBLIC tinympcstatic)
