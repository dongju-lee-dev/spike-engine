#pragma once

#include <algorithm>
#include <any>
#include <cmath>
#include <cstddef>
#include <vector>

#include "snn/core/memory.hpp"
#include "snn/io/encoder/encoder.hpp"

namespace snn
{
    template <HasData T>
    class TTFSEncoder : public Encoder
    {
    public:
        std::size_t max_tick_;
        float min_val_;
        float inv_span_;

        explicit TTFSEncoder(std::size_t max_tick, float min_val, float max_val)
            : max_tick_(max_tick),
              min_val_(min_val),
              inv_span_(1.0f / (max_val - min_val))
        {
        }

        std::vector<F32Buffer> encode(const std::any &raw_input) override
        {
            const T &input = std::any_cast<const T &>(raw_input);
            const auto &data = input.data;
            const std::size_t n = data.size();

            std::vector<F32Buffer> spikes(max_tick_, F32Buffer(n, 0.0f));
            const float t_scale = static_cast<float>(max_tick_ - 1);

            for (std::size_t i = 0; i < n; ++i)
            {
                const float x = std::clamp((static_cast<float>(data[i]) - min_val_) * inv_span_, 0.0f, 1.0f);
                const std::size_t t = std::min(max_tick_ - 1, static_cast<std::size_t>(std::floor((1.0f - x) * t_scale)));
                spikes[t][i] = 1.0f;
            }
            return spikes;
        }
    };
}
