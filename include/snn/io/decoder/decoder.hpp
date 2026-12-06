#pragma once

#include <algorithm>
#include <any>
#include <cstddef>
#include <limits>
#include <vector>

#include "snn/core/memory.hpp"

namespace snn
{
    class Decoder
    {
    public:
        virtual ~Decoder() = default;

        virtual std::any decode(const std::vector<BitBuffer> &row_output) = 0;
    };

    template <typename Vec>
    inline std::size_t argmax_index(const Vec &values)
    {
        if (values.empty())
        {
            return std::numeric_limits<std::size_t>::max();
        }
        auto it = std::max_element(values.begin(), values.end());
        if (*it <= typename Vec::value_type{0})
        {
            return std::numeric_limits<std::size_t>::max();
        }
        return static_cast<std::size_t>(std::distance(values.begin(), it));
    }
}
