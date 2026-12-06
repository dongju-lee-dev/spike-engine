#pragma once

#include <any>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

#include "snn/core/memory.hpp"
#include "snn/io/decoder/decoder.hpp"

namespace snn
{
    class TemporalWeightedDecoder : public Decoder
    {
    public:
        using WeightFn = std::function<float(std::size_t tick, std::size_t total_ticks)>;

        WeightFn weight_fn_;

        explicit TemporalWeightedDecoder(WeightFn weight_fn)
            : weight_fn_(std::move(weight_fn))
        {
        }

        std::any decode(const std::vector<BitBuffer> &row_output) override
        {
            const std::size_t total = row_output.size();
            const std::size_t num = row_output.front().size();

            F32Buffer score(num, 0.0f);
            float *SNN_RESTRICT score_ptr = SNN_ASSUME_ALIGNED(score.data(), 64);

            for (std::size_t t = 0; t < total; ++t)
            {
                const float w = weight_fn_(t, total);
                row_output[t].for_each_true([score_ptr, w](std::size_t i)
                                            { score_ptr[i] += w; });
            }

            return argmax_index(score);
        }
    };
}
