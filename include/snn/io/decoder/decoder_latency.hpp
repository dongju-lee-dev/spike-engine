#pragma once

#include <any>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "snn/core/memory.hpp"
#include "snn/io/decoder/decoder.hpp"

namespace snn
{
    class LatencyDecoder : public Decoder
    {
    public:
        std::any decode(const std::vector<BitBuffer> &row_output) override
        {
            for (const auto &spike : row_output)
            {
                const std::size_t num_words = spike.size_word();
                const std::uint64_t *SNN_RESTRICT words = SNN_ASSUME_ALIGNED(spike.data_.data(), 64);
                for (std::size_t w = 0; w < num_words; ++w)
                {
                    if (words[w] != 0ULL)
                    {
                        return w * 64 + static_cast<std::size_t>(std::countr_zero(words[w]));
                    }
                }
            }

            return std::numeric_limits<std::size_t>::max();
        }
    };
}
