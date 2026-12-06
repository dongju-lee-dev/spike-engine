#pragma once

#include <any>
#include <cstddef>
#include <vector>

#include "snn/core/memory.hpp"
#include "snn/io/decoder/decoder.hpp"

namespace snn
{
    class RateDecoder : public Decoder
    {
    public:
        std::any decode(const std::vector<BitBuffer> &row_output) override
        {
            IndexBuffer count(row_output.front().size(), 0);
            std::size_t *SNN_RESTRICT cnt_ptr = SNN_ASSUME_ALIGNED(count.data(), 64);

            for (const auto &spike : row_output)
            {
                spike.for_each_true([cnt_ptr](std::size_t i)
                                    { cnt_ptr[i]++; });
            }

            return argmax_index(count);
        }
    };
}
