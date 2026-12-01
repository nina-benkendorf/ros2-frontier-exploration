# ROS 2 Jazzy + Gazebo Harmonic + Nav2 + slam_toolbox, headless-capable.
FROM ros:jazzy-ros-base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-navigation2 \
        ros-jazzy-nav2-bringup \
        ros-jazzy-slam-toolbox \
        ros-jazzy-ros-gz \
        ros-jazzy-robot-state-publisher \
        ros-jazzy-rviz2 \
        ros-jazzy-teleop-twist-keyboard \
        python3-numpy \
        python3-scipy \
        python3-matplotlib \
        python3-yaml \
        python3-pytest \
        python3-colcon-common-extensions \
        libegl1 libgl1-mesa-dri mesa-utils \
    && rm -rf /var/lib/apt/lists/*

# CycloneDDS: more reliable lifecycle/service start-up than the default
# Fast DDS on a loaded machine (lost change_state responses stalled Nav2).
RUN apt-get update && apt-get install -y --no-install-recommends ros-jazzy-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*
ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

WORKDIR /ws
COPY src /ws/src
RUN . /opt/ros/jazzy/setup.sh && colcon build --symlink-install

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
