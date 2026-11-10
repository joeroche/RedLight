// Test-only adapter for comparison with the Python/SciPy reference.
#include "igvc_rl/obstacle_detection.hpp"
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
double number()
{
    std::string token;
    if (!(std::cin >> token)) {throw std::runtime_error("Missing coordinate");}
    return std::stod(token);
}
int main()
{
    try {
        igvc::perception::DetectorConfig config;
        config.max_distance_m = number(); config.min_distance_m = number();
        std::cin >> config.height_axis;
        config.min_height_m = number(); config.dbscan_eps_m = number();
        long long minimum;
        std::size_t count;
        if (!(std::cin >> minimum >> count) || minimum < 1) {
            throw std::invalid_argument("Invalid configuration");
        }
        config.dbscan_min_samples = static_cast<std::size_t>(minimum);
        std::vector<igvc::perception::Point> points;
        for (std::size_t i = 0; i < count; ++i) {points.push_back({number(), number(), number()});}
        const auto detection = igvc::perception::detect_obstacles(points, config);
        std::cout << std::setprecision(17) << detection.points.size() << '\n';
        for (std::size_t i = 0; i < detection.points.size(); ++i) {
            const auto & p = detection.points[i];
            std::cout << p.x << ' ' << p.y << ' ' << p.z << ' ' << detection.labels[i] << '\n';
        }
    } catch (const std::exception & error) {std::cerr << error.what() << '\n'; return 1;}
}
