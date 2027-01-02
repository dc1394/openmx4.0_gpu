# Band の初回反復・収束後の比較と固有対の検査

同じ入力、18 MPI × 2 OpenMP、再開なし。初回は原子密度から始める。独立試行で重なり行列 S に差があれば相対ノルムを記載し、初回と最終回で同じ値か検査する。これらの差は同一行列を再生した誤差とは区別する。P、EDM は原子軌道基底の格納ブロックを原子・並進ごとに対応させた相対 Frobenius 差。EDM は両方の計算で力の計算前に採取した場合だけ表示。初回と最終回の Tr(SP)、化学ポテンシャル等を [数値表](band-physical.csv) に記載した。

## Si216B

|変更|対照|SCF|対照|相対ΔS|P 初回|ΔEband 初回|P 最終|EDM 最終|ΔE|最大ΔF|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|checkC-off3-auto|p1-auto|25|25|8.046e-13|2.486e-11|3.979e-13|7.996e-11|—|9.095e-13|1.000e-11|
|checkC-rect-auto|checkC-off3-auto|25|25|8.099e-13|2.476e-11|2.558e-13|8.071e-11|8.160e-11|1.023e-12|1.100e-11|
|checkC-seq-auto|checkC-off3-auto|25|25|8.032e-13|2.403e-11|1.222e-12|2.855e-10|2.803e-10|1.398e-11|4.100e-11|
|checkC-joint-auto|checkC-off3-auto|25|25|8.074e-13|2.452e-11|5.116e-13|4.042e-10|3.965e-10|1.194e-11|5.800e-11|
|checkC-holdAcopies-auto|checkC-off3-auto|25|25|7.997e-13|2.450e-11|1.506e-12|2.678e-11|3.300e-11|0.000e+00|1.000e-12|
|checkC-holdAlimit-auto|checkC-off3-auto|25|25|8.097e-13|2.473e-11|4.832e-13|4.046e-10|3.969e-10|1.296e-11|5.800e-11|
|checkC-holdAowners-auto|checkC-off3-auto|25|25|7.938e-13|2.416e-11|8.242e-13|3.244e-10|3.185e-10|1.194e-11|4.700e-11|
|checkC-holdAzero-auto|checkC-off3-auto|25|25|8.299e-13|2.537e-11|1.648e-12|2.852e-10|2.801e-10|1.296e-11|4.100e-11|
|checkC-lostA-auto|checkC-off3-auto|25|25|8.512e-13|2.583e-11|2.274e-12|2.012e-10|1.983e-10|8.981e-12|3.000e-11|
|checkC-lostQ-auto|checkC-off3-auto|25|25|8.033e-13|2.427e-11|1.563e-12|4.550e-11|4.873e-11|9.095e-13|5.000e-12|
|checkC-lostX-auto|checkC-off3-auto|25|25|8.144e-13|2.484e-11|7.674e-13|1.594e-10|1.575e-10|9.095e-13|2.200e-11|
|checkC-oneholdA-auto|checkC-off3-auto|25|25|8.243e-13|2.512e-11|4.263e-13|6.955e-10|6.814e-10|2.001e-11|1.000e-10|
|checkC-oneholdQ-auto|checkC-off3-auto|25|25|7.988e-13|2.430e-11|5.684e-13|4.045e-10|3.968e-10|1.398e-11|5.800e-11|
|checkC-oneholdX-auto|checkC-off3-auto|25|25|8.397e-13|2.549e-11|1.677e-12|3.244e-10|3.185e-10|1.194e-11|4.700e-11|
|checkC-oneorder-auto|checkC-off3-auto|25|25|8.254e-13|2.510e-11|1.620e-12|4.043e-10|3.966e-10|1.296e-11|5.800e-11|
|checkC-onesimple-auto|checkC-off3-auto|25|25|8.326e-13|2.532e-11|1.165e-12|4.874e-10|4.779e-10|1.501e-11|7.000e-11|
|checkC-pageable1-auto|checkC-off3-auto|25|25|7.877e-13|2.394e-11|1.307e-12|6.960e-10|6.820e-10|2.092e-11|1.000e-10|
|checkC-pageable2-auto|checkC-off3-auto|25|25|8.178e-13|2.495e-11|1.052e-12|3.634e-10|3.565e-10|1.091e-11|5.200e-11|
|checkC-queuedHoldAcopies-auto|checkC-off3-auto|25|25|7.822e-13|2.347e-11|1.450e-12|4.534e-11|4.834e-11|0.000e+00|5.000e-12|
|checkC-queuedSimplecopies-auto|checkC-off3-auto|25|25|8.287e-13|2.521e-11|1.336e-12|4.574e-11|4.923e-11|0.000e+00|5.000e-12|
|checkC-simplecopies-auto|checkC-off3-auto|25|25|8.193e-13|2.500e-11|9.379e-13|6.960e-10|6.820e-10|2.092e-11|1.000e-10|
|checkC-simplelimit-auto|checkC-off3-auto|25|25|8.177e-13|2.514e-11|9.948e-13|2.475e-10|2.433e-10|1.194e-11|3.600e-11|
|checkC-simpleowners-auto|checkC-off3-auto|25|25|8.098e-13|2.431e-11|1.648e-12|6.558e-10|6.426e-10|2.092e-11|9.500e-11|
|checkC-simplezero-auto|checkC-off3-auto|25|25|7.903e-13|2.424e-11|5.969e-13|4.875e-10|4.780e-10|1.398e-11|7.000e-11|
|time-off3-auto|p1-auto|25|25|8.023e-13|2.510e-11|2.558e-13|4.133e-10|—|1.410e-11|6.000e-11|
|time-rect-auto|time-off3-auto|25|25|8.294e-13|2.524e-11|7.105e-13|8.185e-10|8.021e-10|2.206e-11|1.180e-10|
|time-seq-auto|time-off3-auto|25|25|8.007e-13|2.449e-11|6.537e-13|5.914e-10|5.798e-10|1.501e-11|8.500e-11|
|time-joint-auto|time-off3-auto|25|25|8.017e-13|2.468e-11|0.000e+00|4.989e-11|5.281e-11|2.046e-12|6.000e-12|
|time-holdAcopies-auto|time-off3-auto|25|25|7.782e-13|2.365e-11|5.969e-13|2.042e-10|2.010e-10|3.070e-12|2.900e-11|
|time-holdAlimit-auto|time-off3-auto|25|25|8.123e-13|2.500e-11|6.537e-13|1.147e-09|1.123e-09|0.000e+00|1.650e-10|
|time-holdAowners-auto|time-off3-auto|25|25|7.701e-13|2.366e-11|1.137e-13|2.539e-10|2.492e-10|3.979e-12|3.800e-11|
|time-oneholdA-auto|time-off3-auto|25|25|8.133e-13|2.472e-11|5.400e-13|5.002e-11|5.294e-11|1.023e-12|6.000e-12|
|time-oneholdQ-auto|time-off3-auto|25|25|8.130e-13|2.482e-11|1.876e-12|4.509e-10|4.422e-10|1.501e-11|6.500e-11|
|time-oneholdX-auto|time-off3-auto|25|25|7.684e-13|2.407e-11|6.253e-13|4.124e-10|4.045e-10|1.501e-11|5.900e-11|
|time-oneorder-auto|time-off3-auto|25|25|7.848e-13|2.435e-11|1.336e-12|1.336e-10|1.323e-10|7.958e-12|2.000e-11|
|time-onesimple-auto|time-off3-auto|25|25|8.225e-13|2.464e-11|1.307e-12|4.967e-11|5.273e-11|1.023e-12|6.000e-12|
|time-queuedHoldAcopies-auto|time-off3-auto|25|25|8.291e-13|2.532e-11|1.506e-12|4.983e-11|5.309e-11|1.023e-12|6.000e-12|
|time-queuedSimplecopies-auto|time-off3-auto|25|25|8.020e-13|2.475e-11|1.506e-12|4.130e-10|4.051e-10|1.501e-11|6.000e-11|
|time-simplecopies-auto|time-off3-auto|25|25|7.915e-13|2.410e-11|9.663e-13|4.882e-10|4.788e-10|1.603e-11|7.000e-11|
|time-simplelimit-auto|time-off3-auto|25|25|7.906e-13|2.409e-11|1.563e-12|1.270e-10|1.259e-10|3.070e-12|1.800e-11|
|time-simpleowners-auto|time-off3-auto|25|25|7.659e-13|2.396e-11|1.137e-13|4.123e-10|4.043e-10|1.501e-11|5.900e-11|
|time-freeholdA-auto|time-off3-auto|25|25|7.855e-13|2.397e-11|5.684e-14|1.271e-10|1.260e-10|3.070e-12|1.800e-11|
|time-freeorder-auto|time-off3-auto|25|25|7.987e-13|2.470e-11|0.000e+00|2.532e-10|2.487e-10|3.979e-12|3.800e-11|
|time-freesimple-auto|time-off3-auto|25|25|8.059e-13|2.462e-11|3.979e-13|4.884e-10|4.789e-10|1.603e-11|7.000e-11|
|time-holdAnowarm-auto|time-off3-auto|25|25|8.212e-13|2.506e-11|6.537e-13|5.237e-10|5.136e-10|1.705e-11|7.500e-11|
|time-holdAperiodic-auto|time-off3-auto|25|25|8.194e-13|2.497e-11|1.222e-12|2.722e-11|3.359e-11|0.000e+00|1.000e-12|
|time-queuedHoldAowners-auto|time-off3-auto|25|25|7.983e-13|2.407e-11|1.563e-12|4.996e-11|5.269e-11|1.023e-12|6.000e-12|
|time-queuedReuseRect-auto|time-off3-auto|25|25|7.930e-13|2.442e-11|6.253e-13|3.729e-10|3.657e-10|1.501e-11|5.400e-11|
|time-queuedReuseRectBudget-auto|time-off3-auto|25|25|8.041e-13|2.421e-11|2.558e-13|2.527e-10|2.480e-10|1.933e-12|3.800e-11|
|time-queuedReuseRectCopy-auto|time-off3-auto|25|25|7.982e-13|2.473e-11|4.547e-13|8.723e-11|8.779e-11|3.070e-12|1.200e-11|
|time-queuedReuseRectFull-auto|time-off3-auto|25|25|8.252e-13|2.539e-11|1.990e-13|5.118e-11|5.434e-11|1.023e-12|6.000e-12|
|time-queuedReuseRectFullBudget-auto|time-off3-auto|25|25|7.810e-13|2.381e-11|8.527e-13|3.735e-10|3.662e-10|1.501e-11|5.400e-11|
|time-queuedReuseRectFullCopy-auto|time-off3-auto|25|25|7.937e-13|2.443e-11|8.811e-13|4.514e-10|4.427e-10|1.603e-11|6.500e-11|
|time-queuedSimpleowners-auto|time-off3-auto|25|25|8.066e-13|2.484e-11|7.674e-13|4.927e-11|5.241e-11|2.046e-12|6.000e-12|
|time-ring128-auto|time-off3-auto|25|25|7.809e-13|2.422e-11|5.684e-14|9.611e-11|9.604e-11|7.958e-12|1.400e-11|
|time-ring32-auto|time-off3-auto|25|25|7.972e-13|2.433e-11|3.979e-13|4.880e-10|4.786e-10|1.501e-11|7.000e-11|
|time-ring64-auto|time-off3-auto|25|25|7.854e-13|2.444e-11|5.116e-13|5.238e-10|5.135e-10|1.501e-11|7.500e-11|
|time-simplenowarm-auto|time-off3-auto|25|25|7.832e-13|2.442e-11|9.948e-13|7.882e-10|7.724e-10|2.103e-11|1.140e-10|
|time-simpleperiodic-auto|time-off3-auto|25|25|8.207e-13|2.496e-11|5.684e-13|2.909e-10|2.856e-10|1.410e-11|4.200e-11|
|time-split128-auto|time-off3-auto|25|25|7.924e-13|2.392e-11|1.705e-13|2.048e-10|2.016e-10|3.070e-12|2.900e-11|
|time-split32-auto|time-off3-auto|25|25|8.199e-13|2.530e-11|6.537e-13|8.738e-11|8.811e-11|1.023e-12|1.200e-11|
|time-split64-auto|time-off3-auto|25|25|7.908e-13|2.456e-11|4.832e-13|4.128e-10|4.048e-10|1.501e-11|5.900e-11|
|time-sync128-auto|time-off3-auto|25|25|7.703e-13|2.351e-11|1.052e-12|4.883e-11|5.153e-11|1.023e-12|6.000e-12|
|time-sync32-auto|time-off3-auto|25|25|7.785e-13|2.383e-11|5.116e-13|1.733e-10|1.708e-10|5.912e-12|2.600e-11|
|time-sync64-auto|time-off3-auto|25|25|8.057e-13|2.456e-11|1.705e-13|8.779e-11|8.833e-11|1.023e-12|1.200e-11|
|time-rect-FP|time-off3-FP|22|22|7.989e-13|2.433e-11|9.663e-13|4.245e-10|4.298e-10|1.980e-10|6.600e-11|



## Si384B

|変更|対照|SCF|対照|相対ΔS|P 初回|ΔEband 初回|P 最終|EDM 最終|ΔE|最大ΔF|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|checkC-off3-auto|p1-auto|25|25|8.224e-13|2.459e-11|1.592e-12|2.968e-11|—|0.000e+00|3.000e-12|
|checkC-joint-auto|checkC-off3-auto|25|25|8.281e-13|2.521e-11|1.177e-11|3.053e-11|3.639e-11|1.182e-11|3.000e-12|
|checkC-queuedHoldAcopies-auto|checkC-off3-auto|25|25|8.188e-13|2.475e-11|1.705e-13|3.086e-11|3.638e-11|1.137e-12|3.000e-12|
|checkC-queuedSimplecopies-auto|checkC-off3-auto|25|25|8.304e-13|2.517e-11|1.705e-13|3.035e-11|3.628e-11|1.137e-12|3.000e-12|
|time-off3-auto|p1-auto|25|25|8.176e-13|2.506e-11|5.116e-13|2.942e-11|—|0.000e+00|2.000e-12|
|time-rect-auto|time-off3-auto|25|25|8.061e-13|2.477e-11|3.240e-12|2.936e-11|3.515e-11|2.046e-12|2.000e-12|
|time-seq-auto|time-off3-auto|25|25|8.248e-13|2.526e-11|9.777e-12|3.068e-11|3.645e-11|1.091e-11|3.000e-12|
|time-joint-auto|time-off3-auto|25|25|8.211e-13|2.516e-11|8.640e-12|2.949e-11|3.547e-11|1.091e-11|2.000e-12|
|time-holdAcopies-auto|time-off3-auto|25|25|8.038e-13|2.468e-11|5.116e-13|3.054e-11|3.609e-11|0.000e+00|3.000e-12|
|time-holdAlimit-auto|time-off3-auto|25|25|8.178e-13|2.501e-11|2.842e-12|3.020e-11|3.603e-11|1.137e-12|3.000e-12|
|time-holdAowners-auto|time-off3-auto|25|25|8.105e-13|2.500e-11|1.307e-12|3.009e-11|3.589e-11|9.095e-13|3.000e-12|
|time-oneholdA-auto|time-off3-auto|25|25|8.208e-13|2.512e-11|2.274e-13|3.045e-11|3.615e-11|1.137e-12|3.000e-12|
|time-oneholdQ-auto|time-off3-auto|25|25|8.265e-13|2.516e-11|1.251e-12|3.014e-11|3.599e-11|1.137e-12|3.000e-12|
|time-oneholdX-auto|time-off3-auto|25|25|7.883e-13|2.446e-11|5.684e-14|3.340e-11|3.835e-11|3.183e-12|5.000e-12|
|time-oneorder-auto|time-off3-auto|25|25|8.334e-13|2.566e-11|1.933e-12|3.107e-11|3.696e-11|0.000e+00|3.000e-12|
|time-onesimple-auto|time-off3-auto|25|25|8.046e-13|2.471e-11|4.547e-13|3.005e-11|3.576e-11|0.000e+00|3.000e-12|
|time-queuedHoldAcopies-auto|time-off3-auto|25|25|8.124e-13|2.503e-11|5.116e-13|3.043e-11|3.623e-11|1.819e-12|3.000e-12|
|time-queuedSimplecopies-auto|time-off3-auto|25|25|8.242e-13|2.504e-11|7.390e-13|3.142e-11|3.700e-11|1.137e-12|3.000e-12|
|time-simplecopies-auto|time-off3-auto|25|25|8.123e-13|2.496e-11|5.684e-14|2.938e-11|3.526e-11|1.137e-12|2.000e-12|
|time-simplelimit-auto|time-off3-auto|25|25|8.207e-13|2.517e-11|2.046e-12|3.161e-11|3.718e-11|9.095e-13|3.000e-12|
|time-simpleowners-auto|time-off3-auto|25|25|8.131e-13|2.506e-11|1.592e-12|2.964e-11|3.559e-11|0.000e+00|3.000e-12|
|time-asyncH-auto|time-off3-auto|25|25|8.184e-13|2.518e-11|3.411e-13|2.970e-11|3.557e-11|9.095e-13|2.000e-12|
|time-asyncHPBE-auto|time-off3-auto|25|25|8.177e-13|2.515e-11|3.411e-13|2.958e-11|3.564e-11|2.046e-12|2.000e-12|
|time-asyncPBE-auto|time-off3-auto|25|25|8.149e-13|2.491e-11|1.705e-12|3.087e-11|3.638e-11|0.000e+00|3.000e-12|
|time-freeholdA-auto|time-off3-auto|25|25|8.175e-13|2.508e-11|2.956e-12|2.996e-11|3.569e-11|3.183e-12|2.000e-12|
|time-freeorder-auto|time-off3-auto|25|25|8.126e-13|2.505e-11|3.411e-13|3.005e-11|3.592e-11|9.095e-13|2.000e-12|
|time-freesimple-auto|time-off3-auto|25|25|8.399e-13|2.570e-11|1.137e-12|3.055e-11|3.667e-11|0.000e+00|3.000e-12|
|time-orig-auto|time-off3-auto|25|25|8.098e-13|2.493e-11|2.615e-12|3.130e-11|3.680e-11|9.095e-13|3.000e-12|
|time-queuedHoldAowners-auto|time-off3-auto|25|25|8.166e-13|2.507e-11|5.684e-13|3.024e-11|3.602e-11|0.000e+00|3.000e-12|
|time-queuedReuseRect-auto|time-off3-auto|25|25|8.060e-13|2.480e-11|5.684e-13|2.992e-11|3.564e-11|0.000e+00|3.000e-12|
|time-queuedReuseRectBudget-auto|time-off3-auto|25|25|8.111e-13|2.481e-11|1.421e-12|2.987e-11|3.564e-11|1.137e-12|2.000e-12|
|time-queuedReuseRectCopy-auto|time-off3-auto|25|25|7.986e-13|2.476e-11|2.387e-12|2.904e-11|3.488e-11|2.046e-12|2.000e-12|
|time-queuedReuseRectFull-auto|time-off3-auto|25|25|8.030e-13|2.472e-11|8.924e-12|2.946e-11|3.522e-11|1.182e-11|3.000e-12|
|time-queuedReuseRectFullBudget-auto|time-off3-auto|25|25|7.957e-13|2.448e-11|9.493e-12|3.032e-11|3.577e-11|1.091e-11|3.000e-12|
|time-queuedReuseRectFullCopy-auto|time-off3-auto|25|25|7.966e-13|2.468e-11|9.265e-12|2.850e-11|3.441e-11|1.182e-11|2.000e-12|
|time-queuedSimpleowners-auto|time-off3-auto|25|25|8.164e-13|2.494e-11|2.217e-12|2.986e-11|3.569e-11|0.000e+00|3.000e-12|
|time-rect-FP|time-off3-FP|23|23|7.988e-13|2.456e-11|1.137e-12|3.735e-11|4.174e-11|0.000e+00|5.000e-12|



## DNA650

|変更|対照|SCF|対照|相対ΔS|P 初回|ΔEband 初回|P 最終|EDM 最終|ΔE|最大ΔF|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|time-off3-auto|p1-auto|137|138|6.413e-13|2.104e-11|2.501e-12|3.788e-11|—|4.547e-12|7.600e-11|
|time-rect-auto|time-off3-auto|147|137|6.359e-13|2.062e-11|1.137e-12|3.643e-11|4.456e-11|4.911e-11|8.000e-11|
|time-seq-auto|time-off3-auto|85|137|6.396e-13|2.098e-11|2.956e-12|1.353e-10|1.499e-10|1.655e-10|5.130e-10|
|time-joint-auto|time-off3-auto|105|137|6.247e-13|2.030e-11|6.253e-11|2.330e-10|2.258e-10|5.784e-10|5.890e-10|
|time-holdAcopies-auto|time-off3-auto|137|137|6.498e-13|2.152e-11|3.638e-12|5.541e-11|5.728e-11|9.095e-13|1.210e-10|
|time-holdAlimit-auto|time-off3-auto|131|137|6.683e-13|2.213e-11|3.183e-12|1.406e-10|1.345e-10|9.459e-11|2.990e-10|
|time-holdAowners-auto|time-off3-auto|94|137|6.262e-13|2.036e-11|4.547e-13|9.554e-11|1.024e-10|1.664e-10|3.280e-10|
|time-oneholdA-auto|time-off3-auto|127|137|6.332e-13|2.067e-11|2.046e-12|1.260e-10|1.241e-10|2.119e-10|3.060e-10|
|time-oneholdQ-auto|time-off3-auto|139|137|6.051e-13|1.959e-11|3.411e-12|3.266e-11|3.603e-11|1.055e-10|7.000e-11|
|time-oneholdX-auto|time-off3-auto|137|137|6.315e-13|2.069e-11|5.002e-12|3.940e-11|4.408e-11|4.547e-11|7.000e-11|
|time-oneorder-auto|time-off3-auto|93|137|6.265e-13|2.023e-11|3.411e-12|1.525e-10|1.537e-10|3.547e-11|5.330e-10|
|time-onesimple-auto|time-off3-auto|136|137|6.364e-13|2.055e-11|9.095e-13|4.274e-11|4.549e-11|6.094e-11|6.500e-11|
|time-simplecopies-auto|time-off3-auto|136|137|6.109e-13|1.966e-11|4.547e-12|5.129e-11|5.507e-11|9.641e-11|1.220e-10|
|time-simplelimit-auto|time-off3-auto|128|137|6.373e-13|2.084e-11|3.183e-12|1.079e-10|1.057e-10|1.346e-10|2.030e-10|
|time-simpleowners-auto|time-off3-auto|99|137|6.144e-13|2.005e-11|3.865e-12|1.057e-10|1.135e-10|6.030e-10|4.070e-10|
|time-freeholdA-auto|time-off3-auto|123|137|6.423e-13|2.114e-11|2.501e-12|1.176e-10|1.248e-10|1.464e-10|4.740e-10|
|time-freeorder-auto|time-off3-auto|175|137|6.336e-13|2.078e-11|4.547e-13|1.369e-10|1.263e-10|5.275e-11|3.450e-10|
|time-freesimple-auto|time-off3-auto|136|137|6.471e-13|2.142e-11|2.274e-12|3.595e-11|4.000e-11|8.367e-11|8.700e-11|



## FP64での独立した再計算

保存した元の H と S、逆変換後の M 状態の C および固有値で評価した。残差は ‖HC−SCΛ‖F / (‖HC‖F + ‖SCΛ‖F)、直交性は max|C†SC−I|。列ごとの位相や縮退部分空間の回転は比較しない。採取した反復と担当に限る。

|診断|ランク|n|M|反復|初回残差|最大残差|直交性 最大|
|---|---:|---:|---:|---:|---:|---:|---:|
|checkC-off3-Si216B-auto|9|2808|604|1,2,3,11,22,23|4.036e-06|4.216e-05|2.220e-14|
|checkC-rect-Si216B-auto|9|2808|604|1,2,3,11,22,23|4.037e-06|4.218e-05|1.968e-12|
|checkC-seq-Si216B-auto|9|2808|604|1,2,3,11,22,23|4.160e-06|4.208e-05|3.397e-14|
|checkC-joint-Si216B-auto|9|2808|604|1,2,3,11,22,23|4.131e-06|4.209e-05|1.821e-14|
|checkC-holdAcopies-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.400e-15|4.216e-05|2.476e-14|
|checkC-holdAlimit-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.411e-15|4.209e-05|2.442e-14|
|checkC-holdAowners-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.406e-15|4.208e-05|2.454e-14|
|checkC-holdAzero-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.445e-15|4.091e-06|2.420e-14|
|checkC-lostA-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.427e-15|4.228e-05|2.265e-14|
|checkC-lostQ-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.381e-15|4.217e-05|3.429e-14|
|checkC-lostX-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.380e-15|4.220e-05|1.225e-12|
|checkC-oneholdA-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.409e-15|4.200e-05|2.276e-14|
|checkC-oneholdQ-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.425e-15|4.211e-05|2.465e-14|
|checkC-oneholdX-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.383e-15|4.208e-05|2.320e-14|
|checkC-oneorder-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.419e-15|4.210e-05|2.420e-14|
|checkC-onesimple-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.400e-15|4.211e-05|2.187e-14|
|checkC-pageable1-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.450e-15|4.198e-05|2.265e-14|
|checkC-pageable2-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.450e-15|4.209e-05|2.465e-14|
|checkC-queuedHoldAcopies-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.347e-15|4.217e-05|2.354e-14|
|checkC-queuedSimplecopies-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.447e-15|4.217e-05|2.309e-14|
|checkC-simplecopies-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.413e-15|4.200e-05|2.409e-14|
|checkC-simplelimit-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.401e-15|4.206e-05|2.354e-14|
|checkC-simpleowners-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.379e-15|4.199e-05|2.409e-14|
|checkC-simplezero-Si216B-auto|9|2808|604|1,2,3,11,22,23|5.417e-15|4.083e-06|8.467e-13|
|checkC-off3-Si384B-auto|9|4992|1075|1,2,3,11,23,24|5.954e-15|2.147e-05|2.376e-10|
|checkC-joint-Si384B-auto|9|4992|1075|1,2,3,11,23,24|8.130e-15|2.130e-05|1.896e-12|
|checkC-queuedHoldAcopies-Si384B-auto|9|4992|1075|1,2,3,11,23,24|5.952e-15|2.121e-05|4.723e-14|
|checkC-queuedSimplecopies-Si384B-auto|9|4992|1075|1,2,3,11,23,24|6.029e-15|2.133e-05|4.845e-14|



最大列残差、入力と出力の SHA-256 を [一覧](panel-residuals.csv) に収録した。
