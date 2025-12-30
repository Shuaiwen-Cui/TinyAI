/**
 * @file cnn_model_params.h
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief CNN Model Parameters - Model weights and biases
 * @version 1.0
 * @date 2025-12-29
 * @copyright Copyright (c) 2025
 *
 * @details
 * This file declares the CNN model parameters extracted from the trained PyTorch model.
 * Parameters are defined as constant arrays in cnn_model_params.cpp.
 */

#pragma once

/* DEPENDENCIES */
#include "tiny_ai_config.h"

#ifdef __cplusplus
extern "C"
{
#endif

// Conv1D layer parameters
// Weight shape: [out_channels=4][in_channels=1][kernel_size=3]
extern const float CNN_CONV1_WEIGHT[4][1][3];
extern const float CNN_CONV1_BIAS[4];

// BatchNorm1d layer parameters
extern const float CNN_BN1_WEIGHT[4];      // gamma (scale)
extern const float CNN_BN1_BIAS[4];       // beta (shift)
extern const float CNN_BN1_MEAN[4];       // running mean
extern const float CNN_BN1_VAR[4];         // running variance

// Linear (FC) layer parameters
// Weight shape: [out_features=3][in_features=4]
extern const float CNN_FC_WEIGHT[3][4];
extern const float CNN_FC_BIAS[3];

#ifdef __cplusplus
}
#endif

