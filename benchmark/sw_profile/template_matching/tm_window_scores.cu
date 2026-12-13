namespace {

constexpr int block_size = 128;

template <bool sparse>
__device__ void score_window(const int* input, const int* weights,
                             const int* events, const int* offsets,
                             const long long* window_sum, const long long* window_square_sum,
                             const long long* template_sum, const long long* template_variance,
                             int neurons, int width, int windows, int window_offset,
                             int* reduction, int* product_sum, float* scores) {
    const int window = window_offset + blockIdx.x;
    const int template_id = blockIdx.y;
    const int lane = threadIdx.x;
    const int elements = neurons * width;
    const int start = window * neurons;
    const int* weight = weights + template_id * elements;
    int partial = 0;

    if (sparse) {
        // Events are sorted by the flattened (time, neuron) index.
        const int first = offsets[window];
        const int last = offsets[window + width];
        for (int i = first + lane; i < last; i += block_size) {
            const int index = events[i];
            partial += input[index] * weight[index - start];
        }
    } else {
        for (int i = lane; i < elements; i += block_size) {
            partial += input[start + i] * weight[i];
        }
    }

    reduction[lane] = partial;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            reduction[lane] += reduction[lane + stride];
        }
        __syncthreads();
    }

    if (lane == 0) {
        const int output = template_id * windows + window;
        const double sum = window_sum[window];
        const double variance = elements * static_cast<double>(window_square_sum[window]) - sum * sum;
        const double denominator = static_cast<double>(template_variance[template_id]) * variance;
        const double numerator = elements * static_cast<double>(reduction[0]) - template_sum[template_id] * sum;
        product_sum[output] = reduction[0];
        scores[output] = denominator > 0.0
            ? static_cast<float>(numerator * numerator / denominator)
            : __int_as_float(0x7fc00000);  // Quiet NaN for zero-variance windows.
    }
}

}  // namespace

extern "C" __global__ void dense_scores(
    const int* input, const int* weights, const int* events, const int* offsets,
    const long long* window_sum, const long long* window_square_sum,
    const long long* template_sum, const long long* template_variance,
    int neurons, int width, int windows, int window_offset, int* product_sum, float* scores) {
    __shared__ int reduction[block_size];
    score_window<false>(input, weights, events, offsets, window_sum, window_square_sum,
                        template_sum, template_variance, neurons, width, windows, window_offset,
                        reduction, product_sum, scores);
}

extern "C" __global__ void sparse_scores(
    const int* input, const int* weights, const int* events, const int* offsets,
    const long long* window_sum, const long long* window_square_sum,
    const long long* template_sum, const long long* template_variance,
    int neurons, int width, int windows, int window_offset, int* product_sum, float* scores) {
    __shared__ int reduction[block_size];
    score_window<true>(input, weights, events, offsets, window_sum, window_square_sum,
                        template_sum, template_variance, neurons, width, windows, window_offset,
                        reduction, product_sum, scores);
}
