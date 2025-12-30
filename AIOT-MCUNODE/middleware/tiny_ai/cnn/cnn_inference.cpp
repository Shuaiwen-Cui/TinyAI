/**
 * @file cnn_inference.cpp
 * @author SHUAIWEN CUI (SHUAIWEN001@e.ntu.edu.sg)
 * @brief CNN Inference - Neural network forward pass implementation
 * @version 1.0
 * @date 2025-12-29
 * @copyright Copyright (c) 2025
 */

#include "cnn_inference.h"
#include <math.h>
#include <string.h>

#ifdef __cplusplus
extern "C"
{
#endif

// Internal layer implementations
static void conv1d_layer(const float* input, int input_len, float* output);
static void batchnorm1d_layer(const float* input, int input_len, float* output);
static void relu_activation(float* data, int len);
static void global_avg_pool1d(const float* input, int input_len, int channels, float* output);
static void linear_layer(const float* input, float* output);

tiny_error_t cnn_inference_forward(const float* input,
                                    float* output,
                                    int input_length)
{
    // Parameter validation
    if (input == NULL || output == NULL)
    {
        return TINY_ERR_DSP_NULL_POINTER;
    }

    if (input_length != CNN_INPUT_LENGTH)
    {
        return TINY_ERR_DSP_INVALID_LENGTH;
    }

    // Intermediate buffers
    float conv_output[4 * CNN_INPUT_LENGTH];  // [4 channels, input_length]
    float bn_output[4 * CNN_INPUT_LENGTH];
    float pooled_output[4];  // After GlobalAveragePooling
    float logits[CNN_OUTPUT_CLASSES];

    // Forward pass
    // 1. Conv1D: (1, 128, 1) -> (1, 128, 4) -> reshape to (4, 128)
    conv1d_layer(input, input_length, conv_output);

    // 2. BatchNorm1d: (4, 128) -> (4, 128)
    batchnorm1d_layer(conv_output, input_length, bn_output);

    // 3. ReLU: (4, 128) -> (4, 128)
    relu_activation(bn_output, 4 * input_length);

    // 4. GlobalAveragePooling1d: (4, 128) -> (4,)
    global_avg_pool1d(bn_output, input_length, 4, pooled_output);

    // 5. Linear: (4,) -> (3,)
    linear_layer(pooled_output, logits);

    // Copy output
    memcpy(output, logits, CNN_OUTPUT_CLASSES * sizeof(float));

    return TINY_OK;
}

static void conv1d_layer(const float* input, int input_len, float* output)
{
    // Conv1D: in_channels=1, out_channels=4, kernel_size=3, padding=1 (same padding)
    // Input shape: (1, input_len) - single channel
    // Output shape: (4, input_len) - 4 channels
    // Weight: CNN_CONV1_WEIGHT[out_channel][in_channel][kernel_idx]
    // Bias: CNN_CONV1_BIAS[out_channel]

    // For each output channel
    for (int out_ch = 0; out_ch < 4; out_ch++)
    {
        // For each output position
        for (int out_pos = 0; out_pos < input_len; out_pos++)
        {
            float sum = CNN_CONV1_BIAS[out_ch];  // Start with bias

            // Convolution: sum over kernel and input channel
            for (int k = 0; k < 3; k++)  // kernel_size = 3
            {
                int in_pos = out_pos + k - 1;  // padding=1: center kernel at out_pos
                
                // Handle padding (same padding: pad with 0)
                if (in_pos >= 0 && in_pos < input_len)
                {
                    sum += input[in_pos] * CNN_CONV1_WEIGHT[out_ch][0][k];
                }
            }

            // Store output: output[out_ch * input_len + out_pos]
            output[out_ch * input_len + out_pos] = sum;
        }
    }
}

static void batchnorm1d_layer(const float* input, int input_len, float* output)
{
    // BatchNorm1d: 4 channels
    // Formula: output = (input - mean) / sqrt(var + eps) * weight + bias
    // Input shape: (4, input_len)
    // Output shape: (4, input_len)

    const float eps = CNN_EPS;

    // For each channel
    for (int ch = 0; ch < 4; ch++)
    {
        float mean = CNN_BN1_MEAN[ch];
        float var = CNN_BN1_VAR[ch];
        float weight = CNN_BN1_WEIGHT[ch];
        float bias = CNN_BN1_BIAS[ch];

        float scale = weight / sqrtf(var + eps);

        // For each position in this channel
        for (int pos = 0; pos < input_len; pos++)
        {
            int idx = ch * input_len + pos;
            output[idx] = (input[idx] - mean) * scale + bias;
        }
    }
}

static void relu_activation(float* data, int len)
{
    // ReLU: max(0, x)
    for (int i = 0; i < len; i++)
    {
        if (data[i] < 0.0f)
        {
            data[i] = 0.0f;
        }
    }
}

static void global_avg_pool1d(const float* input, int input_len, int channels, float* output)
{
    // GlobalAveragePooling1d: average over the sequence length dimension
    // Input shape: (channels, input_len)
    // Output shape: (channels,)

    for (int ch = 0; ch < channels; ch++)
    {
        float sum = 0.0f;
        for (int pos = 0; pos < input_len; pos++)
        {
            sum += input[ch * input_len + pos];
        }
        output[ch] = sum / input_len;
    }
}

static void linear_layer(const float* input, float* output)
{
    // Linear: in_features=4, out_features=3
    // Input: (4,)
    // Output: (3,)
    // Weight: CNN_FC_WEIGHT[out_feature][in_feature]
    // Bias: CNN_FC_BIAS[out_feature]
    // Formula: output[i] = sum(input[j] * weight[i][j]) + bias[i]

    for (int out = 0; out < 3; out++)
    {
        float sum = CNN_FC_BIAS[out];  // Start with bias
        for (int in = 0; in < 4; in++)
        {
            sum += input[in] * CNN_FC_WEIGHT[out][in];
        }
        output[out] = sum;
    }
}

#ifdef __cplusplus
}
#endif

