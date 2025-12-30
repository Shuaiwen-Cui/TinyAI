/**
 * @file cnn_model_params.cpp
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief CNN Model Parameters - Model weights and biases definition
 * @version 1.0
 * @date 2025-12-29
 * @copyright Copyright (c) 2025
 *
 * @details
 * Model parameters extracted from trained PyTorch model.
 * These will be populated in Step 4 after extracting from the trained model.
 */

#include "cnn_model_params.h"

// Conv1D layer parameters
// Extracted from trained PyTorch model: best_model_pytorch.pth
const float CNN_CONV1_WEIGHT[4][1][3] = {
    {{-0.875794f, 0.453720f, 0.294640f}},
    {{-0.559047f, -0.498912f, -0.269510f}},
    {{0.445317f, 0.307043f, 0.432590f}},
    {{0.503648f, 0.004041f, -0.472607f}}
};

const float CNN_CONV1_BIAS[4] = {
    -0.440567f, 0.286844f, 0.282937f, -0.278347f
};

// BatchNorm1d layer parameters
const float CNN_BN1_WEIGHT[4] = {8.025308f, 7.188724f, 6.866292f, 5.394949f};
const float CNN_BN1_BIAS[4] = {-3.121187f, 3.003937f, -10.929958f, 0.413907f};
const float CNN_BN1_MEAN[4] = {-0.441283f, 0.286395f, 0.282805f, -0.278084f};
const float CNN_BN1_VAR[4] = {0.696132f, 1.008854f, 0.795501f, 0.296945f};

// Linear (FC) layer parameters
const float CNN_FC_WEIGHT[3][4] = {
    {7.092318f, -2.682819f, 21.507708f, -1.259220f},
    {-9.403499f, 3.736379f, -14.998789f, -3.110125f},
    {4.772423f, -1.960449f, -20.850632f, 4.468518f}
};

const float CNN_FC_BIAS[3] = {-1.872071f, 4.364683f, -2.629817f};

