#pragma once

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "snn/core/memory.hpp"
#include "snn/io/encoder/encoder.hpp"

namespace snn
{
    template <HasData T>
    class RateEncoder : public Encoder
    {
    public:
        std::size_t max_tick_;
        float max_rate_;
        float min_val_;
        float inv_span_;
        std::mt19937 rng_;

        explicit RateEncoder(std::size_t max_tick, float max_rate, float min_val, float max_val, std::uint32_t seed)
            : max_tick_(max_tick),
              max_rate_(max_rate),
              min_val_(min_val),
              inv_span_(1.0f / (max_val - min_val)),
              rng_(seed)
        {
        }

        std::vector<F32Buffer> encode(const std::any &raw_input) override
        {
            const T &input = std::any_cast<const T &>(raw_input);
            const auto &data = input.data;
            const std::size_t n = data.size();

            std::vector<F32Buffer> spikes(max_tick_, F32Buffer(n, 0.0f));

            F32Buffer probs(n);
            float *SNN_RESTRICT probs_ptr = SNN_ASSUME_ALIGNED(probs.data(), 64);
            const auto *SNN_RESTRICT data_ptr = data.data();
            const float min_v = min_val_;
            const float inv_s = inv_span_;
            const float mr = max_rate_;

#pragma omp simd aligned(probs_ptr : 64)
            for (std::size_t i = 0; i < n; ++i)
            {
                const float x = std::clamp((static_cast<float>(data_ptr[i]) - min_v) * inv_s, 0.0f, 1.0f);
                probs_ptr[i] = x * mr;
            }

            constexpr float inv_u32 = 1.0f / 4294967296.0f;
            for (std::size_t t = 0; t < max_tick_; ++t)
            {
                float *SNN_RESTRICT spk_ptr = SNN_ASSUME_ALIGNED(spikes[t].data(), 64);
                for (std::size_t i = 0; i < n; ++i)
                {
                    if (static_cast<float>(rng_()) * inv_u32 < probs_ptr[i])
                    {
                        spk_ptr[i] = 1.0f;
                    }
                }
            }
            return spikes;
        }
    };
}
