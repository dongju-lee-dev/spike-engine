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
    class BurstEncoder : public Encoder
    {
    public:
        std::size_t max_tick_;
        std::size_t max_burst_;
        std::size_t interval_;
        float min_val_;
        float inv_span_;

        explicit BurstEncoder(std::size_t max_tick, std::size_t max_burst, std::size_t interval, float min_val, float max_val)
            : max_tick_(max_tick),
              max_burst_(max_burst),
              interval_(interval),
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
            const float b_scale = static_cast<float>(max_burst_);

            for (std::size_t i = 0; i < n; ++i)
            {
                const float x = std::clamp((static_cast<float>(data[i]) - min_val_) * inv_span_, 0.0f, 1.0f);
                const std::size_t burst_count = static_cast<std::size_t>(std::round(x * b_scale));

                for (std::size_t k = 0; k < burst_count; ++k)
                {
                    const std::size_t t = k * interval_;
                    if (t >= max_tick_)
                    {
                        break;
                    }
                    spikes[t][i] = 1.0f;
                }
            }

            return spikes;
        }
    };
}
