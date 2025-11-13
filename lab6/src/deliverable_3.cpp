#include <deque>
#include <optional>
#include <string>
#include <vector>
#include <utility>
#include <tuple>
#include <chrono>

#include "rclcpp/rclcpp.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/pose_with_covariance_stamped.hpp"
#include "visualization_msgs/msg/marker.hpp"
#include "visualization_msgs/msg/marker_array.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include "tf2/exceptions.h"

// YOLO result message
#include "ultralytics_ros/msg/yolo_result.hpp"

// GTSAM
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Cal3_S2.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/ProjectionFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/nonlinear/Marginals.h>

using gtsam::Symbol;
using gtsam::Pose3;
using gtsam::Point3;
using ultralytics_ros::msg::YoloResult;

class BearTriangulatorNode : public rclcpp::Node {
public:
  BearTriangulatorNode()
  : Node("deliverable_3"),
    tf_buffer_(this->get_clock()),
    tf_listener_(tf_buffer_) {

    // Frames (match your friend's code)
    fixed_frame_  = this->declare_parameter<std::string>("fixed_frame",  "world");
    camera_frame_ = this->declare_parameter<std::string>("camera_frame", "openni_rgb_frame");

    // Camera intrinsics from bag
    caminfo_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      "/camera/rgb/camera_info", 10,
      std::bind(&BearTriangulatorNode::caminfoCb, this, std::placeholders::_1));

    // *** IMPORTANT: use /yolo_result, not /yolo/detections ***
    std::string det_topic =
      this->declare_parameter<std::string>("detections_topic", "/yolo_result");

    det_sub_ = create_subscription<YoloResult>(
      det_topic, 10,
      std::bind(&BearTriangulatorNode::detCb, this, std::placeholders::_1));

    RCLCPP_INFO(get_logger(), "Subscribing to detections on: %s", det_topic.c_str());

    auto qos_latched = rclcpp::QoS(1).reliable().transient_local(); // RViz-friendly
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
      "/cortex_marker_array", qos_latched);

    // Re-publish last markers so RViz always sees them
    republish_timer_ = this->create_wall_timer(
      std::chrono::milliseconds(200),  // 5 Hz
      [this]() {
        if (!last_markers_.markers.empty()) {
          auto t = this->now();
          for (auto &m : last_markers_.markers) m.header.stamp = t;
          marker_pub_->publish(last_markers_);
        }
      });

    pose_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("bear_pose", 1);
    cov_pub_  = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>("bear_pose_cov", 1);

    RCLCPP_INFO(get_logger(),
      "Deliverable-3 ready. fixed_frame='%s', camera_frame='%s'. Waiting for /camera/rgb/camera_info and /yolo_result",
      fixed_frame_.c_str(), camera_frame_.c_str());
  }

private:
  struct Meas {
    double u{}, v{};   // pixel
    Pose3  Twc;        // world <- camera
  };

  // --- Camera info callback ---
  void caminfoCb(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
    if (msg->k.size() >= 9) {
      double fx = msg->k[0], fy = msg->k[4], cx = msg->k[2], cy = msg->k[5];
      K_ = gtsam::Cal3_S2(fx, fy, 0.0, cx, cy);
      have_caminfo_ = true;
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000,
                           "Got camera info: fx=%.1f fy=%.1f cx=%.1f cy=%.1f", fx, fy, cx, cy);
    }
  }

  // --- YOLO result callback (/yolo_result) ---
  void detCb(const YoloResult::SharedPtr msg) {
    if (!have_caminfo_) return;

    // Get current camera pose in fixed_frame_
    geometry_msgs::msg::TransformStamped T;
    try {
      T = tf_buffer_.lookupTransform(fixed_frame_, camera_frame_, tf2::TimePointZero);
    } catch (const tf2::TransformException& ex) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "TF not available: %s", ex.what());
      return;
    }

    Pose3 Twc(
      gtsam::Rot3::Quaternion(
        T.transform.rotation.w,
        T.transform.rotation.x,
        T.transform.rotation.y,
        T.transform.rotation.z),
      gtsam::Point3(
        T.transform.translation.x,
        T.transform.translation.y,
        T.transform.translation.z));

    // camera path breadcrumb
    cam_path_.emplace_back(Twc.translation().x(),
                           Twc.translation().y(),
                           Twc.translation().z());
    if (cam_path_.size() > 2000) cam_path_.pop_front();

    // *** IMPORTANT: detections are inside msg->detections.detections ***
    const auto & det_arr = msg->detections.detections;

    for (const auto& d : det_arr) {
      if (d.results.empty()) continue;
      const auto& hyp = d.results.front().hypothesis;

      // Filter by class label string (teddy / bear)
      if (hyp.class_id.find("teddy") == std::string::npos &&
          hyp.class_id.find("bear")  == std::string::npos) {
        continue;
      }

      const auto& bb = d.bbox;
      meas_.push_back({bb.center.position.x, bb.center.position.y, Twc});
      used_poses_.push_back(Twc);
      if (used_poses_.size() > 1000) used_poses_.erase(used_poses_.begin());
    }

    // Solve when enough measurements exist
    if (meas_.size() >= min_obs_) {
      solveAndPublish();
    }

    // Publish camera path + red arrows
    publishPathAndArrows();
  }

  // --- GTSAM solve for teddy landmark ---
  void solveAndPublish() {
    using gtsam::GenericProjectionFactor;

    gtsam::NonlinearFactorGraph graph;
    gtsam::Values init;

    // One landmark 'L0'
    const Symbol L('L', 0);
    init.insert(L, Point3(0.0, 0.0, 1.0)); // rough guess

    auto measNoise = gtsam::noiseModel::Isotropic::Sigma(2, reproj_sigma_);
    auto Kptr = boost::make_shared<gtsam::Cal3_S2>(K_);

    size_t i = 0;
    for (const auto& m : meas_) {
      Symbol Xi('x', i++);
      init.insert(Xi, m.Twc);

      auto priorNoise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 1e-6,1e-6,1e-6, 1e-6,1e-6,1e-6).finished());
      graph.add(gtsam::PriorFactor<Pose3>(Xi, m.Twc, priorNoise));

      gtsam::Point2 z(m.u, m.v);
      graph.add(GenericProjectionFactor<Pose3, Point3, gtsam::Cal3_S2>(
        z, measNoise, Xi, L, Kptr));
    }

    gtsam::LevenbergMarquardtParams p; p.setVerbosity("ERROR");
    gtsam::LevenbergMarquardtOptimizer opt(graph, init, p);
    gtsam::Values result = opt.optimize();

    Point3 Lhat = result.at<Point3>(L);
    RCLCPP_INFO(get_logger(), "Bear (%s) ≈ [%.3f, %.3f, %.3f]",
                fixed_frame_.c_str(), Lhat.x(), Lhat.y(), Lhat.z());

    // PoseStamped for logging
    geometry_msgs::msg::PoseStamped ps;
    ps.header.frame_id = fixed_frame_;
    ps.header.stamp    = now();
    ps.pose.position.x = Lhat.x();
    ps.pose.position.y = Lhat.y();
    ps.pose.position.z = Lhat.z();
    ps.pose.orientation.w = 1.0;
    pose_pub_->publish(ps);

    // Covariance (optional but nice)
    geometry_msgs::msg::PoseWithCovarianceStamped pwc;
    pwc.header = ps.header;
    pwc.pose.pose = ps.pose;
    pwc.pose.covariance.fill(0.0);

    try {
      gtsam::Marginals marg(graph, result);
      gtsam::Matrix3 cov = marg.marginalCovariance(L);
      pwc.pose.covariance[0]  = cov(0,0);
      pwc.pose.covariance[7]  = cov(1,1);
      pwc.pose.covariance[14] = cov(2,2);
      pwc.pose.covariance[1]  = cov(0,1); pwc.pose.covariance[6]  = cov(1,0);
      pwc.pose.covariance[2]  = cov(0,2); pwc.pose.covariance[12] = cov(2,0);
      pwc.pose.covariance[8]  = cov(1,2); pwc.pose.covariance[13] = cov(2,1);
    } catch (...) {
      // leave zeros if Marginals fails
    }
    cov_pub_->publish(pwc);

    // Purple teddy sphere marker
    visualization_msgs::msg::MarkerArray arr;
    visualization_msgs::msg::Marker sphere;
    sphere.header = ps.header;
    sphere.ns = "teddy";
    sphere.id = 0;
    sphere.type = visualization_msgs::msg::Marker::SPHERE;
    sphere.action = visualization_msgs::msg::Marker::ADD;
    sphere.pose = ps.pose;
    sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.30;
    sphere.color.r = 0.60f; sphere.color.g = 0.20f; sphere.color.b = 0.80f; sphere.color.a = 0.95f;
    arr.markers.push_back(sphere);

    marker_pub_->publish(arr);
    last_markers_ = arr;
  }

  // --- Camera path + red arrows ---
  void publishPathAndArrows() {
    visualization_msgs::msg::MarkerArray arr;

    // Green line strip (camera path)
    visualization_msgs::msg::Marker path;
    path.header.frame_id = fixed_frame_;
    path.header.stamp = now();
    path.ns = "camera_path";
    path.id = 0;
    path.type = visualization_msgs::msg::Marker::LINE_STRIP;
    path.action = visualization_msgs::msg::Marker::ADD;
    path.scale.x = 0.01;
    path.color.g = 1.0f; path.color.a = 1.0f;

    path.points.reserve(cam_path_.size());
    for (const auto& p : cam_path_) {
      geometry_msgs::msg::Point gp;
      gp.x = std::get<0>(p);
      gp.y = std::get<1>(p);
      gp.z = std::get<2>(p);
      path.points.push_back(gp);
    }
    arr.markers.push_back(path);

    // Red arrows for each used detection pose
    if (!used_poses_.empty()) {
      int id = 0;
      for (const auto& Twc : used_poses_) {
        gtsam::Point3 t = Twc.translation();
        gtsam::Point3 tip_world = Twc.transformFrom(gtsam::Point3(0.25, 0.0, 0.0));

        visualization_msgs::msg::Marker a;
        a.header.frame_id = fixed_frame_;
        a.header.stamp = now();
        a.ns = "used_detections";
        a.id = ++id;
        a.type = visualization_msgs::msg::Marker::ARROW;
        a.action = visualization_msgs::msg::Marker::ADD;

        geometry_msgs::msg::Point p0, p1;
        p0.x = t.x();       p0.y = t.y();       p0.z = t.z();
        p1.x = tip_world.x(); p1.y = tip_world.y(); p1.z = tip_world.z();
        a.points = {p0, p1};

        a.scale.x = 0.02; // shaft diameter
        a.scale.y = 0.04; // head diameter
        a.scale.z = 0.04; // head length
        a.color.r = 1.0f; a.color.g = 0.0f; a.color.b = 0.0f; a.color.a = 0.95f;
        arr.markers.push_back(a);
      }
    }

    // keep teddy sphere too if available
    for (const auto &m : last_markers_.markers) {
      if (m.ns == "teddy") {
        arr.markers.push_back(m);
        break;
      }
    }

    marker_pub_->publish(arr);
    last_markers_ = arr;
  }

  // --- Members ---
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr caminfo_sub_;
  rclcpp::Subscription<YoloResult>::SharedPtr det_sub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr cov_pub_;
  visualization_msgs::msg::MarkerArray last_markers_;
  rclcpp::TimerBase::SharedPtr republish_timer_;

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;

  bool have_caminfo_{false};
  gtsam::Cal3_S2 K_;

  std::deque<std::tuple<double,double,double>> cam_path_;
  std::vector<Meas>   meas_;
  std::vector<Pose3>  used_poses_;

  std::string fixed_frame_{"world"};
  std::string camera_frame_{"openni_rgb_frame"};

  const size_t min_obs_ = 10;
  const double reproj_sigma_ = 1.5;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<BearTriangulatorNode>());
  rclcpp::shutdown();
  return 0;
}
