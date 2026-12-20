#pragma once

#include <any>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "snn/io/loader/loader.hpp"

struct MNISTSample
{
    std::vector<std::uint8_t> data;
    std::uint8_t label;
};

class MNISTLoader : public snn::Loader
{
public:
    MNISTLoader(const std::string &images_path, const std::string &labels_path)
    {
        load_idx(images_path, labels_path);
    }

    void reset() override
    {
        index_ = 0;
    }

    bool next() override
    {
        if (samples_.empty())
        {
            return false;
        }

        if (index_ + 1 >= samples_.size())
        {
            return false;
        }

        ++index_;
        return true;
    }

    std::any get() override
    {
        return samples_[index_];
    }

    std::size_t len() override
    {
        return samples_.size();
    }

private:
    std::vector<MNISTSample> samples_;
    std::size_t index_;

    static std::uint32_t read_be_u32(std::ifstream &ifs)
    {
        std::uint8_t bytes[4]{};
        if (!ifs.read(reinterpret_cast<char *>(bytes), 4))
        {
            throw std::runtime_error("Failed to read IDX header");
        }

        return (static_cast<std::uint32_t>(bytes[0]) << 24 |
                static_cast<std::uint32_t>(bytes[1]) << 16 |
                static_cast<std::uint32_t>(bytes[2]) << 8 |
                static_cast<std::uint32_t>(bytes[3]));
    }

    void load_idx(const std::string &images_path, const std::string &labels_path)
    {
        std::ifstream img_file(images_path, std::ios::binary);
        if (!img_file.is_open())
        {
            throw std::runtime_error("Fail to open image file: " + images_path);
        }

        std::ifstream lbl_file(labels_path, std::ios::binary);
        if (!lbl_file.is_open())
        {
            throw std::runtime_error("Failed to open label file: " + labels_path);
        }

        const std::uint32_t img_magic = read_be_u32(img_file);
        const std::uint32_t num_images = read_be_u32(img_file);
        const std::uint32_t rows = read_be_u32(img_file);
        const std::uint32_t cols = read_be_u32(img_file);

        const std::uint32_t lbl_magic = read_be_u32(lbl_file);
        const std::uint32_t num_labels = read_be_u32(lbl_file);

        if (img_magic != 2051)
        {
            throw std::runtime_error("Invalid image IDX magic number.");
        }
        if (lbl_magic != 2049)
        {
            throw std::runtime_error("Invalid label IDX magic number.");
        }
        if (num_images != num_labels)
        {
            throw std::runtime_error("Image count and label count do not match.");
        }

        const std::size_t image_size = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        samples_.resize(num_images);

        for (std::uint32_t i = 0; i < num_images; ++i)
        {
            auto &sample = samples_[i];
            sample.data.resize(image_size);

            if (!img_file.read(reinterpret_cast<char *>(sample.data.data()), static_cast<std::streamsize>(image_size)))
            {
                throw std::runtime_error("Failed to read imaeg pixel data.");
            }
            if (!lbl_file.read(reinterpret_cast<char *>(&sample.label), 1))
            {
                throw std::runtime_error("Failed to read label data.");
            }
        }
    }
};