#pragma once

#include <any>
#include <chrono>
#include <memory>
#include <thread>
#include <vector>
#include <iomanip>
#include <iostream>
#include <functional>

#include "snn/network/network.hpp"
#include "snn/io/loader/loader.hpp"
#include "snn/io/encoder/encoder.hpp"
#include "snn/io/decoder/decoder.hpp"
#include "snn/learning/learning.hpp"

namespace snn
{
    class Engine
    {
    public:
        using TestFn = std::function<float(const std::any &, const std::any &)>;

        std::unique_ptr<Loader> loader_train_;
        std::unique_ptr<Loader> loader_test_;
        std::unique_ptr<Encoder> encoder_;
        std::unique_ptr<Decoder> decoder_;
        std::unique_ptr<Network> network_;

        std::vector<std::unique_ptr<LearningRule>> learning_rules_;

        Engine(
            std::unique_ptr<Loader> loader_train,
            std::unique_ptr<Loader> loader_test,
            std::unique_ptr<Encoder> encoder,
            std::unique_ptr<Decoder> decoder,
            std::unique_ptr<Network> network,
            std::vector<std::unique_ptr<LearningRule>> learning_rules)
            : loader_train_(std::move(loader_train)),
              loader_test_(std::move(loader_test)),
              encoder_(std::move(encoder)),
              decoder_(std::move(decoder)),
              network_(std::move(network)),
              learning_rules_(std::move(learning_rules))
        {
            unsigned int n = std::thread::hardware_concurrency();

            std::cout << "cores : " << n << '\n'
                      << std::endl;
        }

        ~Engine() = default;

        void test(const std::size_t max_tick, TestFn test_fn)
        {
            const static F32Buffer nd = F32Buffer();
            float r = 0.0f;

            loader_test_->reset();

            for (std::size_t count = 0; loader_test_->next(); count++)
            {
                network_->reset();

                const std::any row_data = loader_test_->get();
                const std::vector<F32Buffer> input_data = encoder_->encode(row_data);
                const std::size_t input_len = input_data.size();
                std::vector<BitBuffer> output_data;

                for (std::size_t tick = 0; tick < max_tick; ++tick)
                {
                    output_data.push_back(BitBuffer());
                    network_->step(tick < input_len ? input_data[tick] : nd, output_data.back());
                }

                const std::any out_row_data = decoder_->decode(output_data);
                r += test_fn(row_data, out_row_data);
            }

            r = r / static_cast<float>(loader_test_->len()) * 100.0f;

            std::cout << "Accuracy :" << std::fixed << std::setprecision(2) << r << "%\n" << std::flush;
            std::cout.unsetf(std::ios::fixed);
        }

        void train(const std::size_t max_tick, const std::size_t epoch)
        {
            const static F32Buffer nb = F32Buffer();

            auto start_time = std::chrono::steady_clock::now();

            for (std::size_t e = 0; e < epoch; ++e)
            {
                loader_train_->reset();

                std::size_t last_p = 0;

                for (std::size_t count = 0; loader_train_->next(); count++)
                {
                    network_->reset();

                    for (const auto &lr : learning_rules_)
                    {
                        lr->reset();
                    }

                    const std::any row_data = loader_train_->get();

                    for (const auto &lr : learning_rules_)
                    {
                        lr->start(row_data);
                    }

                    const std::vector<F32Buffer> input_data = encoder_->encode(row_data);
                    const std::size_t input_len = input_data.size();
                    std::vector<BitBuffer> output_data;

                    for (std::size_t tick = 0; tick < max_tick; ++tick)
                    {
                        output_data.push_back(BitBuffer());

                        network_->step(tick < input_len ? input_data[tick] : nb, output_data.back());

                        for (const auto &lr : learning_rules_)
                        {
                            lr->step(tick);
                        }
                    }

                    const std::any out_row_data = decoder_->decode(output_data);

                    for (const auto &lr : learning_rules_)
                    {
                        lr->end(out_row_data);
                    }

                    std::size_t current_p = (count * 100) / loader_train_->len();

                    if (current_p > last_p)
                    {
                        last_p = current_p;

                        auto now = std::chrono::steady_clock::now();
                        std::chrono::duration<double> elapsed = now - start_time;
                        long long total_sec = static_cast<long long>(elapsed.count());

                        long long h = total_sec / 3600;
                        long long m = (total_sec % 3600) / 60;
                        long long s = total_sec % 60;

                        std::cout << "\r"
                                  << e << "/" << epoch << ", "
                                  << count << "/" << loader_train_->len() << ", "
                                  << std::setw(3) << current_p << "%, "
                                  << std::setfill('0') << std::setw(2) << h << ":" << std::setw(2) << m << ":" << std::setw(2) << s
                                  << "          "
                                  << std::flush;
                    }
                }

                std::cout << "\n"
                          << std::flush;
            }
        }
    };
}