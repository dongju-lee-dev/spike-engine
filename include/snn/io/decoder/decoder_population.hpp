#pragma once

#include <algorithm>
#include <any>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "snn/core/memory.hpp"
#include "snn/io/decoder/decoder.hpp"

namespace snn
{
    class PopulationDecoder : public Decoder
    {
    public:
        std::vector<std::size_t> start_;
        std::vector<std::size_t> end_;

        explicit PopulationDecoder(std::vector<std::size_t> start, std::vector<std::size_t> end)
            : start_(std::move(start)),
              end_(std::move(end))
        {
        }

        std::any decode(const std::vector<BitBuffer> &row_output) override
        {
            const std::size_t len = start_.size();
            IndexBuffer score(len, 0);

            for (const auto &spike : row_output)
            {
                const std::size_t num_words = spike.size_word();
                const std::uint64_t *SNN_RESTRICT words = SNN_ASSUME_ALIGNED(spike.data_.data(), 64);

                for (std::size_t c = 0; c < len; ++c)
                {
                    const std::size_t s = start_[c];
                    const std::size_t e = end_[c];
                    const std::size_t w_start = s / 64;
                    const std::size_t w_end = std::min((e - 1) / 64 + 1, num_words);
                    std::size_t sum = 0;

                    for (std::size_t w = w_start; w < w_end; ++w)
                    {
                        std::uint64_t mask = ~0ULL;
                        if (w == w_start && (s % 64) != 0)
                        {
                            mask &= (~0ULL << (s % 64));
                        }
                        if (w == (e - 1) / 64 && (e % 64) != 0)
                        {
                            mask &= ((1ULL << (e % 64)) - 1ULL);
                        }
                        sum += static_cast<std::size_t>(std::popcount(words[w] & mask));
                    }
                    score[c] += sum;
                }
            }

            return argmax_index(score);
        }
    };
}
