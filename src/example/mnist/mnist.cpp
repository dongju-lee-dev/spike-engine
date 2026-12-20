/*
dataset source
https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz
*/

#include <any>
#include <cstddef>
#include <memory>
#include <vector>

#include "example/mnist/mnist.hpp"
#include "snn/engine/engine.hpp"
#include "snn/engine/engine_monitor.hpp"
#include "snn/io/decoder/decoder_rate.hpp"
#include "snn/io/encoder/encoder_rate.hpp"
#include "snn/learning/learning.hpp"
#include "snn/learning/r_stdp.hpp"
#include "snn/network/network.hpp"
#include "snn/neuron/neuron_lif.hpp"
#include "snn/neuron/neuron_wta.hpp"
#include "snn/synapse/synapse_dense.hpp"
#include "snn/synapse/synapse_utils.hpp"

int main()
{
    constexpr std::size_t kInputSize = 28 * 28;
    constexpr std::size_t kOutputSize = 10;
    constexpr std::size_t kMaxTick = 50;
    constexpr std::size_t kEpochs = 1;

    auto train_loader = std::make_unique<MNISTLoader>(
        "data/mnist/train-images-idx3-ubyte",
        "data/mnist/train-labels-idx1-ubyte");
    auto test_loader = std::make_unique<MNISTLoader>(
        "data/mnist/t10k-images-idx3-ubyte",
        "data/mnist/t10k-labels-idx1-ubyte");

    auto encoder = std::make_unique<snn::RateEncoder<MNISTSample>>(
        kMaxTick, 0.5f, 0.0f, 255.0f, 42);
    auto decoder = std::make_unique<snn::RateDecoder>();

    auto network = std::make_unique<snn::Network>();

    const std::size_t in_id = network->add_neuron(
        std::make_unique<snn::NeuronContext>(
            std::make_unique<snn::LIFNeuron>(
                kInputSize,
                snn::LIFConfig{.v_threshold = 1.0f, .v_reset = 0.0f, .decay = 0.0f})));

    const std::size_t out_id = network->add_neuron(
        std::make_unique<snn::NeuronContext>(
            std::make_unique<snn::WTANeuron<snn::LIFNeuron>>(
                snn::WTAConfig{.inhibition = 0.5f, .radius = 0},
                kOutputSize,
                snn::LIFConfig{.v_threshold = 1.0f, .v_reset = 0.0f, .decay = 0.9f})));

    auto syn = std::make_unique<snn::DenseSynapse>(kInputSize, kOutputSize);
    snn::init_uniform(*syn, 0.0f, 0.05f, 42);

    const std::size_t syn_id = network->add_synapse(
        std::make_unique<snn::SynapseContext>(std::move(syn), in_id, out_id));

    network->init();

    auto reward_fn = [](const std::any &in, const std::any &out) -> float
    {
        const auto &sample = std::any_cast<const MNISTSample &>(in);
        const auto pred = std::any_cast<std::size_t>(out);
        return (pred == sample.label) ? 1.0f : -1.0f;
    };

    std::vector<std::unique_ptr<snn::LearningRule>> learning_rules;
    learning_rules.push_back(
        std::make_unique<snn::R_STDP<snn::R_STDPWeight::Add, snn::R_STDPMode::Asymmetric>>(
            network->get_neuron_context(in_id),
            network->get_neuron_context(out_id),
            network->get_synapse_context(syn_id),
            reward_fn,
            snn::R_STDPConfig{
                .tau_plus = 20.0f,
                .tau_minus = 20.0f,
                .tau_e = 50.0f,
                .eta = 0.005f,
                .w_min = 0.0f,
                .w_max = 1.0f,
            }));

    auto test_fn = [](const std::any &in, const std::any &out) -> float
    {
        const auto &sample = std::any_cast<const MNISTSample &>(in);
        const auto pred = std::any_cast<std::size_t>(out);
        return (pred == sample.label) ? 1.0f : 0.0f;
    };

    snn::EngineMonitor monitor;

    snn::EngineConfig cfg{
        .epoch = kEpochs,
        .max_tick = kMaxTick,
        .test_fn = test_fn,
        .state_fn = [&monitor](const snn::EngineState &state)
        {
            monitor.render(state);
        }};

    snn::Engine engine(
        std::move(cfg),
        std::move(train_loader),
        std::move(test_loader),
        std::move(encoder),
        std::move(decoder),
        std::move(network),
        std::move(learning_rules));

    engine.train();
    engine.test();

    return 0;
}
