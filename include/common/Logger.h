#ifndef LOGGER_H
#define LOGGER_H

#ifdef DEBUG_BUILD 

#include <iostream>
#include <fstream>
#include <mutex>
#include <string>
#include <filesystem>

class Logger {
public:
    static Logger& getInstance() {
        static Logger instance;
        return instance;
    }

    void logFunctionCall(const std::string& functionName) {
        std::lock_guard<std::mutex> lock(mutex_);

        //to console
        std::cout << "[DEBUG] " << functionName << std::endl;
        std::cout.flush();

        // output logfile
        logFile_ << "[DEBUG] " << functionName << std::endl;
    }

private:
    Logger() {
        std::filesystem::create_directory("logs"); // make logs
        logFile_.open("logs/log.txt", std::ios::out | std::ios::app);
    }

    ~Logger() {
        if (logFile_.is_open()) {
            logFile_.close();
        }
    }

    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;

    std::ofstream logFile_;
    std::mutex mutex_;
};

// log macro
#define LOG_FUNCTION_CALL() Logger::getInstance().logFunctionCall(__PRETTY_FUNCTION__)

#else // relase

#define LOG_FUNCTION_CALL() // 

#endif // DEBUG_BUILD

#endif // LOGGER_H