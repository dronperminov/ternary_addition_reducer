#include <iostream>
#include <fstream>
#include <filesystem>
#include <ctime>
#include <omp.h>

#include "src/arg_parser.h"
#include "src/scheme_reducer.h"

bool makeDirectory(const std::string &path) {
    std::error_code err;
    if (std::filesystem::create_directories(path, err))
        return true;

    if (std::filesystem::exists(path))
        return true;

    std::cerr << "Unable to create directory \"" << path << "\": " << err.message() << std::endl;
    return false;
}

int main(int argc, char *argv[]) {
    ArgParser parser("ternary_addition_reducer", "Find best additions number of the ternary fast matrix multiplication scheme");
    parser.add("--count", "-c", ArgType::Natural, "Number of reducers", "8");
    parser.add("--threads", "-t", ArgType::Natural, "Number of OpenMP threads", std::to_string(omp_get_max_threads()));

    parser.addSection("Input / output");
    parser.add("--input-path", "-i", ArgType::Path, "Path to input file with initial scheme", "", true);
    parser.add("--output-path", "-o", ArgType::Path, "Output directory for reduced schemes", "schemes");

    parser.addSection("Strategies weights");
    parser.add("--ga-weight", "-ga", ArgType::Real, "Weight of greedy alternative strategy", "0.25");
    parser.add("--gr-weight", "-gr", ArgType::Real, "Weight of greedy random strategy", "0.1");
    parser.add("--wr-weight", "-wr", ArgType::Real, "Weight of weighted random strategy", "0.1");
    parser.add("--gi-weight", "-gi", ArgType::Real, "Weight of greedy intersections strategy", "0.5");
    parser.add("--gp-weight", "-gp", ArgType::Real, "Weight of greedy potential strategy", "0.0");
    parser.add("--mix-weight", "-mix", ArgType::Real, "Weight of mixed strategy", "0.05");

    parser.addSection("Other parameters");
    parser.add("--part-initialization-rate", ArgType::Real, "Probability of partial fresh variable initialization from best solution (from 0.0 to 1.0)", "0.3");
    parser.add("--start-additions", ArgType::Natural, "Upper bound of additions for check optimality", "0");
    parser.add("--max-no-improvements", ArgType::Natural, "Max iterations without improvements", "10");
    parser.add("--top-count", ArgType::Natural, "Number of top reducers for reporting", "10");
    parser.add("--seed", ArgType::Natural, "Random seed, 0 uses time-based seed", "0");

    if (!parser.parse(argc, argv))
        return 0;

    std::string inputPath = parser["-i"];
    std::string outputPath = parser["-o"];

    int count = std::stoi(parser["--count"]);
    int threads = std::stoi(parser["--threads"]);
    double partialInitializationRate = std::stod(parser["--part-initialization-rate"]);
    int startAdditions = std::stoi(parser["--start-additions"]);
    int maxNoImprovements = std::stoi(parser["--max-no-improvements"]);
    int topCount = std::stoi(parser["--top-count"]);
    int seed = std::stoi(parser["--seed"]);

    StrategyWeights strategyWeights;
    strategyWeights.greedyAlternative = std::stod(parser["--ga-weight"]);
    strategyWeights.greedyRandom = std::stod(parser["--gr-weight"]);
    strategyWeights.weightedRandom = std::stod(parser["--wr-weight"]);
    strategyWeights.greedyIntersections = std::stod(parser["--gi-weight"]);
    strategyWeights.greedyPotential = std::stod(parser["--gp-weight"]);
    strategyWeights.mix = std::stod(parser["--mix-weight"]);

    if (strategyWeights.getTotal() <= 0) {
        std::cerr << "Strategy weights are invalid (sum <= 0)" << std::endl;
        return -1;
    }

    if (seed == 0)
        seed = time(0);

    std::cout << "Start additions reduction algorithm with parameters:" << std::endl;
    std::cout << "- count: " << count << std::endl;
    std::cout << "- threads: " << threads << std::endl;
    std::cout << "- input path: " << inputPath << std::endl;
    std::cout << "- output path: " << outputPath << std::endl;
    std::cout << "- partial initialization rate: " << partialInitializationRate << std::endl;

    if (startAdditions > 0)
        std::cout << "- start additions: " << startAdditions << std::endl;

    std::cout << "- max no improvements: " << maxNoImprovements << std::endl;
    std::cout << "- top count: " << topCount << std::endl;
    std::cout << "- seed: " << seed << std::endl;
    std::cout << std::endl;

    std::cout << "Strategy selection weights:" << std::endl;
    std::cout << "- greedy intersections: " << strategyWeights.greedyIntersections << std::endl;
    std::cout << "- greedy alternative: " << strategyWeights.greedyAlternative << std::endl;
    std::cout << "- greedy random: " << strategyWeights.greedyRandom << std::endl;
    std::cout << "- weighted random: " << strategyWeights.weightedRandom << std::endl;
    std::cout << "- greedy potential: " << strategyWeights.greedyPotential << std::endl;
    std::cout << "- mix: " << strategyWeights.mix << std::endl;
    std::cout << std::endl;

    if (!makeDirectory(outputPath))
        return -1;

    std::ifstream f(inputPath);
    if (!f) {
        std::cerr << "Unable to open file \"" << inputPath << "\"" << std::endl;
        return -1;
    }

    SchemeReducer reducer(count, threads, outputPath, strategyWeights, seed);
    bool correct = reducer.initialize(f);
    f.close();

    if (!correct)
        return -1;

    reducer.reduce(maxNoImprovements, startAdditions, partialInitializationRate, topCount);
    return 0;
}
