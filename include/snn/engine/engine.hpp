#pragma once

#include <any>
#include <chrono>
#include <memory>
#include <vector>
#include <functional>

#include "snn/network/network.hpp"
#include "snn/io/loader/loader.hpp"
#include "snn/io/encoder/encoder.hpp"
#include "snn/io/decoder/decoder.hpp"
#include "snn/learning/learning.hpp"

namespace snn
{
    enum class EnginePhase
    {
        Done,
        Train,
        Test
    };

    struct EngineState
    {
        EnginePhase phase = EnginePhase::Done;
        std::size_t epoch = 0;
        std::size_t total_epochs = 0;
        std::size_t sample = 0;
        std::size_t total_sample = 0;
        double elapsed_sec = 0.0;
        float accuracy = 0.0f;
    };

    using ETestFn = std::function<float(const std::any &, const std::any &)>;
    using EStateFn = std::function<void(const EngineState &)>;

    struct EngineConfig
    {
        std::size_t epoch;
        std::size_t max_tick;
        ETestFn test_fn;
        EStateFn state_fn;
    };

    class Engine
    {
    public:
        std::unique_ptr<Loader> loader_train_;
        std::unique_ptr<Loader> loader_test_;
        std::unique_ptr<Encoder> encoder_;
        std::unique_ptr<Decoder> decoder_;
        std::unique_ptr<Network> network_;
        std::vector<std::unique_ptr<LearningRule>> learning_rules_;

        EngineConfig cfg_;
        std::vector<BitBuffer> out_buff_;
        inline static const F32Buffer null_buff_{};

        Engine(
            EngineConfig cfg,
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
              learning_rules_(std::move(learning_rules)),
              cfg_(std::move(cfg)),
              out_buff_(cfg.max_tick)
        {
        }

        ~Engine() = default;

        void test()
        {
            const auto start_time = std::chrono::steady_clock::now();
            float r = 0.0f;

            EngineState st = {EnginePhase::Test, 0, 0, 1, loader_test_->len(), 0.0, 0.0f};
            cfg_.state_fn(st);

            loader_test_->reset();

            while (loader_test_->next())
            {
                network_->reset();

                for (auto &buf : out_buff_)
                {
                    buf.clear();
                }

                const std::any row_data = loader_test_->get();
                const std::vector<F32Buffer> input_data = encoder_->encode(row_data);

                for (std::size_t tick = 0; tick < cfg_.max_tick; ++tick)
                {
                    network_->step(tick < input_data.size() ? input_data[tick] : null_buff_, out_buff_[tick]);

                    if (tick >= input_data.size() && !network_->is_active())
                        break;
                }

                const std::any out_row_data = decoder_->decode(out_buff_);
                r += cfg_.test_fn(row_data, out_row_data);

                st.sample++;
                st.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
                st.accuracy = r / static_cast<float>(st.sample - 1);
                cfg_.state_fn(st);
            }

            st.phase = EnginePhase::Done;
            cfg_.state_fn(st);
        }

        void train()
        {
            EngineState st = {EnginePhase::Train, 0, cfg_.epoch, 0, loader_train_->len(), 0.0, 0.0f};
            cfg_.state_fn(st);

            for (std::size_t e = 0; e < cfg_.epoch; ++e)
            {
                const auto start_time = std::chrono::steady_clock::now();
                float r = 0.0f;

                st.epoch = e + 1;
                st.sample = 1;
                st.elapsed_sec = 0.0;
                st.accuracy = 0.0f;
                cfg_.state_fn(st);

                loader_train_->reset();

                while (loader_train_->next())
                {
                    network_->reset();

                    for (auto &buf : out_buff_)
                    {
                        buf.clear();
                    }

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

                    for (std::size_t tick = 0; tick < cfg_.max_tick; ++tick)
                    {
                        network_->step(tick < input_data.size() ? input_data[tick] : null_buff_, out_buff_[tick]);

                        for (const auto &lr : learning_rules_)
                        {
                            lr->step(tick);
                        }

                        if (tick >= input_data.size() && !network_->is_active())
                            break;
                    }

                    const std::any out_row_data = decoder_->decode(out_buff_);

                    for (const auto &lr : learning_rules_)
                    {
                        lr->end(out_row_data);
                    }

                    r += cfg_.test_fn(row_data, out_row_data);

                    st.sample++;
                    st.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
                    st.accuracy = r / static_cast<float>(st.sample - 1);
                    cfg_.state_fn(st);
                }
            }

            st.phase = EnginePhase::Done;
            cfg_.state_fn(st);
        }
    };
}