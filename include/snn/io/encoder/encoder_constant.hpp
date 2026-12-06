#pragma once

#include <algorithm>
#include <any>
#include <cstddef>
#include <vector>

#include "snn/core/memory.hpp"
#include "snn/io/encoder/encoder.hpp"

namespace snn
{
    template <HasData T>
    class ConstantEncoder : public Encoder
    {
    public:
        std::size_t max_tick_;
        float scale_;
        float min_val_;
        float inv_span_;

        explicit ConstantEncoder(std::size_t max_tick, float scale, float min_val, float max_val)
            : max_tick_(max_tick),
              scale_(scale),
              min_val_(min_val),
              inv_span_(1.0f / (max_val - min_val))
        {
        }

        std::vector<F32Buffer> encode(const std::any &raw_input) override
        {
            const T &input = std::any_cast<const T &>(raw_input);
            const auto &data = input.data;
            const std::size_t n = data.size();

            F32Buffer frame(n, 0.0f);
            float *SNN_RESTRICT frame_ptr = SNN_ASSUME_ALIGNED(frame.data(), 64);
            const auto *SNN_RESTRICT data_ptr = data.data();
            const float min_v = min_val_;
            const float inv_s = inv_span_;
            const float sc = scale_;

#pragma omp simd aligned(frame_ptr : 64)
            for (std::size_t i = 0; i < n; ++i)
            {
                frame_ptr[i] = std::clamp((static_cast<float>(data_ptr[i]) - min_v) * inv_s, 0.0f, 1.0f) * sc;
            }

            return std::vector<F32Buffer>(max_tick_, frame);
        }
    };
}
