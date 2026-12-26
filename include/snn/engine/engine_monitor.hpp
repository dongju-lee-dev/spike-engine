#pragma once

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#include "snn/engine/engine.hpp"

namespace snn
{
    class EngineMonitor
    {
    public:
        explicit EngineMonitor()
            : last_state_(),
              line_open_(false)
        {
            enable_ansi_escape();
        }

        void render(const EngineState &state)
        {
            const bool is_done = state.phase == EnginePhase::Done;
            const bool is_complete = (state.total_sample > 0) && (state.sample >= state.total_sample);
            const bool changed_epoch = state.epoch != last_state_.epoch;
            const bool changed_phase = state.phase != last_state_.phase;
            const bool interval_elapsed = (state.elapsed_sec - last_state_.elapsed_sec) >= 0.5;

            const bool should_render = is_done || is_complete || changed_epoch || changed_phase || interval_elapsed;
            if (!should_render)
                return;

            last_state_ = state;

            if (is_done)
            {
                if (line_open_)
                {
                    std::cout << '\n'
                              << std::flush;
                    line_open_ = false;
                }
                return;
            }

            const double ratio = (state.total_sample > 0)
                                     ? std::clamp(static_cast<double>(state.sample) / static_cast<double>(state.total_sample), 0.0, 1.0)
                                     : 0.0;
            const double rate = (state.elapsed_sec > 0.0)
                                    ? static_cast<double>(state.sample) / state.elapsed_sec
                                    : 0.0;
            const double eta = (state.sample > 0 && state.total_sample >= state.sample && rate > 0.0)
                                   ? static_cast<double>(state.total_sample - state.sample) / rate
                                   : -1.0;

            const std::string prefix = (state.phase == EnginePhase::Train)
                                           ? "[TRAIN " + std::to_string(state.epoch) + " / " + std::to_string(state.total_epochs) + "] "
                                           : "[TEST] ";

            std::ostringstream pct_ss, rate_ss, acc_ss;
            pct_ss << std::fixed << std::setprecision(1) << std::setw(5) << (ratio * 100.0) << '%';
            rate_ss << std::fixed << std::setprecision(1) << rate << " it/s";
            acc_ss << std::fixed << std::setprecision(1) << (state.accuracy * 100.0f) << '%';

            const std::string right =
                " " + pct_ss.str() +
                " (" + std::to_string(state.sample) + " / " + std::to_string(state.total_sample) + ")" +
                " | " + rate_ss.str() +
                " | " + format_hms(state.elapsed_sec) + " < " + format_hms(eta) +
                " | " + acc_ss.str() + " ";

            const std::size_t term_w = terminal_width();
            const std::size_t used_w = prefix.size() + 2 + right.size();
            const std::size_t bar_w = (term_w > used_w + 5) ? (term_w - used_w) : 5;

            std::cout << '\r'
                      << prefix
                      << '[' << make_arrow_bar(ratio, bar_w) << ']'
                      << right
                      << "\033[K";

            if (is_complete)
            {
                std::cout << '\n';
                line_open_ = false;
            }
            else
            {
                line_open_ = true;
            }

            std::cout << std::flush;
        }

    private:
        EngineState last_state_;
        bool line_open_;

        static void enable_ansi_escape() noexcept
        {
#ifdef _WIN32
            HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
            if (hOut == INVALID_HANDLE_VALUE || hOut == nullptr)
                return;

            DWORD mode = 0;
            if (!GetConsoleMode(hOut, &mode))
                return;

#ifdef ENABLE_VIRTUAL_TERMINAL_PROCESSING
            SetConsoleMode(hOut, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
#endif
#endif
        }

        [[nodiscard]] static std::size_t terminal_width() noexcept
        {
#ifdef _WIN32
            CONSOLE_SCREEN_BUFFER_INFO csbi{};
            HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
            if (hOut != INVALID_HANDLE_VALUE && hOut != nullptr &&
                GetConsoleScreenBufferInfo(hOut, &csbi))
            {
                const int cols = csbi.srWindow.Right - csbi.srWindow.Left + 1;
                if (cols > 0)
                    return static_cast<std::size_t>(cols);
            }
#else
            struct winsize ws{};
            if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0)
                return static_cast<std::size_t>(ws.ws_col);
#endif
            return 80;
        }

        [[nodiscard]] static std::string format_hms(double sec)
        {
            if (sec < 0.0 || !std::isfinite(sec))
                return "--:--:--";

            const long long total = static_cast<long long>(sec);
            std::ostringstream oss;
            oss << std::setfill('0')
                << std::setw(2) << (total / 3600) << ':'
                << std::setw(2) << ((total % 3600) / 60) << ':'
                << std::setw(2) << (total % 60);
            return oss.str();
        }

        [[nodiscard]] static std::string make_arrow_bar(double ratio, std::size_t width)
        {
            ratio = std::clamp(ratio, 0.0, 1.0);

            std::string bar;
            bar.reserve(width * 3);

            if (ratio >= 1.0)
            {
                for (std::size_t i = 0; i < width; ++i)
                    bar += "━";
                return bar;
            }

            if (ratio <= 0.0)
            {
                for (std::size_t i = 0; i < width; ++i)
                    bar += "─";
                return bar;
            }

            const std::size_t filled = static_cast<std::size_t>(ratio * static_cast<double>(width));
            const std::size_t remain = (width > filled + 1) ? (width - filled - 1) : 0;

            for (std::size_t i = 0; i < filled; ++i)
                bar += "━";
            bar += "╸";

            for (std::size_t i = 0; i < remain; ++i)
                bar += "─";

            return bar;
        }
    };
}