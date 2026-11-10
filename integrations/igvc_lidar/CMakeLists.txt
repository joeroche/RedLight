cmake_minimum_required(VERSION 3.16)
project(mlai_lidar LANGUAGES CXX)
find_package(ament_cmake QUIET)
option(MLAI_BUILD_ROS "Build the ROS2 node and install launch/config resources" ${ament_cmake_FOUND})
set(UPSTREAM "${CMAKE_CURRENT_SOURCE_DIR}/upstream")
set(CORE "${UPSTREAM}/src/igvc_rl/perception/cpp")
set(CONFIG "${UPSTREAM}/sim/gazebo/igvc_blender_course/config")

add_library(obstacle_detection_core STATIC "${CORE}/obstacle_detection.cpp")
target_compile_features(obstacle_detection_core PUBLIC cxx_std_17)
target_include_directories(obstacle_detection_core PUBLIC "${CORE}/include")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(obstacle_detection_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(obstacle_core_probe "${CORE}/test/obstacle_core_probe.cpp")
  target_link_libraries(obstacle_core_probe PRIVATE obstacle_detection_core)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME dbscan_parity
    COMMAND "${CMAKE_COMMAND}" -E env
      "IGVC_OBSTACLE_CORE_PROBE=$<TARGET_FILE:obstacle_core_probe>"
      "PYTHONPATH=${UPSTREAM}"
      "${Python3_EXECUTABLE}" -m pytest -q "${UPSTREAM}/tests/perception")
endif()

if(MLAI_BUILD_ROS)
  find_package(ament_cmake REQUIRED)
  set(ROS_DEPENDENCIES rclcpp sensor_msgs std_msgs geometry_msgs visualization_msgs
                      rcl_interfaces tf2 tf2_ros)
  foreach(DEPENDENCY IN LISTS ROS_DEPENDENCIES)
    find_package(${DEPENDENCY} REQUIRED)
  endforeach()
  add_executable(obstacle_detector "${UPSTREAM}/src/igvc_rl/ros/cpp/obstacle_detector_node.cpp")
  target_link_libraries(obstacle_detector PRIVATE obstacle_detection_core)
  ament_target_dependencies(obstacle_detector ${ROS_DEPENDENCIES})
  install(TARGETS obstacle_detector DESTINATION lib/${PROJECT_NAME})
  install(FILES "${CONFIG}/obstacle_detector.yaml" "${CONFIG}/lidar.rviz"
          config/point_cloud_bridge.yaml DESTINATION share/${PROJECT_NAME}/config)
  install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
  install(FILES "${UPSTREAM}/src/igvc_rl/ros/verify_lidar.py"
          DESTINATION share/${PROJECT_NAME}/tools RENAME upstream_verify_lidar.py)
  install(PROGRAMS tools/verify_lidar.py DESTINATION lib/${PROJECT_NAME})
  ament_package()
endif()
