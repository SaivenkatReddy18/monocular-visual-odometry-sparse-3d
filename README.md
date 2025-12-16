# Monocular Visual Odometry + Sparse 3D (MiniCity ROS2 Bag)

This repo contains a simple **monocular Visual Odometry (VO)** pipeline (2D trajectory) and an optional **sparse 3D point cloud** visualization from a **ROS2 bag** (MiniCity dataset).

---

## Prerequisites

### OS / Tools
- Ubuntu (WSL2 is OK) + Bash
- **ROS2 Jazzy** installed and sourced
- `rosbag2` available (`ros2 bag ...`)
- Python **3.12+**
- `git`

### Python packages (inside a virtualenv)
- `opencv-python`
- `numpy`
- `matplotlib`
- `pyyaml`
- (optional for ROS image extraction) `rclpy`, `cv_bridge` (these come with ROS2 install)

---

## Paths used in our local setup (edit if yours differ)

> These paths match **our** machine layout exactly.

- Bag folder (example):  
  `~/bags/minicity_3lap_visual`  *(your bag directory may differ; see NOTE below)*

- Extracted dataset root:  
  `/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/minicity_3lap_visual/minicity_3lap_visual/extracted/`

- Images directory:  
  `/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/minicity_3lap_visual/minicity_3lap_visual/extracted/images/`

- Camera intrinsics YAML:  
  `/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/minicity_3lap_visual/minicity_3lap_visual/extracted/meta/camera_info.yaml`

- VO code directory:  
  `/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/monocular_vo/src/`

- Output directory (generated):  
  `/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/monocular_vo/output/`

**NOTE about bag path:** your bag is wherever you recorded / downloaded it. The README shows the commands; just replace the bag folder accordingly.

---

## 1) ROS2 environment setup (every new terminal)

Run this in **each** terminal you use for ROS2 work:

```bash
source /opt/ros/jazzy/setup.bash
unset ROS_LOCALHOST_ONLY
export ROS_DOMAIN_ID=0
```

---

## 2) Play the bag (Terminal A)

Go to the bag directory and play it with simulated time:

```bash
cd ~/bags/minicity_3lap_visual   # <-- change to your bag folder
ros2 bag play . --clock -l -r 0.3
```

Keep Terminal A running while you extract metadata/images.

**Quick sanity check that topics exist:**
```bash
ros2 topic list | grep camera
ros2 topic list | grep clock
```

---

## 3) Extract camera intrinsics (Terminal B)

Create the meta folder and dump one `CameraInfo` message to YAML.

First, confirm the camera_info topic name:

```bash
ros2 topic list | grep camera_info
```

Common candidates:
- `/camera/camera/color/camera_info`
- `/camera/color/camera_info`
- `/camera/rgb/camera_info`

Then run (example uses `/camera/camera/color/camera_info`):

```bash
mkdir -p "/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/minicity_3lap_visual/minicity_3lap_visual/extracted/meta"

ros2 topic echo --once /camera/camera/color/camera_info \
  > "/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/minicity_3lap_visual/minicity_3lap_visual/extracted/meta/camera_info.yaml"
```

If you get: **"Could not determine the type for the passed topic"**, it means either:
- the bag is not playing, or
- the topic name is wrong, or
- ROS_DOMAIN_ID / discovery mismatch.

Fix the topic name and retry.

---

## 4) Extract images from the bag (Terminal B)

### Option A (recommended): Use a small ROS2 Python subscriber to save frames

Create this script anywhere (example path shown). It subscribes to an image topic and saves PNG frames.

**Create** `save_images_ros2.py`:
```bash
cd /mnt/c/Users/seris/Downloads/SEM3/ComputerVision
nano save_images_ros2.py
```

Paste this:

```python
import os
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2

class Saver(Node):
    def __init__(self):
        super().__init__("image_saver")
        self.declare_parameter("topic", "/camera/camera/color/image_raw")
        self.declare_parameter("out_dir", "/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/minicity_3lap_visual/minicity_3lap_visual/extracted/images")
        self.declare_parameter("max_frames", 200000)

        self.topic = self.get_parameter("topic").value
        self.out_dir = self.get_parameter("out_dir").value
        self.max_frames = int(self.get_parameter("max_frames").value)

        os.makedirs(self.out_dir, exist_ok=True)
        self.bridge = CvBridge()
        self.idx = 0

        self.sub = self.create_subscription(Image, self.topic, self.cb, 10)
        self.get_logger().info(f"Saving images from {self.topic} -> {self.out_dir}")

    def cb(self, msg: Image):
        if self.idx >= self.max_frames:
            return
        cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        out = os.path.join(self.out_dir, f"{self.idx:06d}.png")
        cv2.imwrite(out, cv_img)
        self.idx += 1
        if self.idx % 100 == 0:
            self.get_logger().info(f"saved {self.idx}")

def main():
    rclpy.init()
    node = Saver()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
```

Now, with the bag still playing in Terminal A:

1) Confirm the image topic:
```bash
ros2 topic list | grep image
```

2) Run the saver (adjust `topic:=...` if needed):
```bash
python3 save_images_ros2.py \
  --ros-args \
  -p topic:=/camera/camera/color/image_raw \
  -p out_dir:=/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/minicity_3lap_visual/minicity_3lap_visual/extracted/images
```

Stop it anytime with `Ctrl+C` once you have enough frames.

### Option B (if you already have images)
If your `extracted/images/` already exists, just verify counts:

```bash
ls -1 "/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/minicity_3lap_visual/minicity_3lap_visual/extracted/images" | wc -l
```

If you have `.ini` sidecar files (Windows artifacts), delete them:
```bash
find "/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/minicity_3lap_visual/minicity_3lap_visual/extracted/images" -type f -name "*.ini" -delete
```

---

## 5) Python virtual environment setup (WSL-safe)



Create venv at:
`/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/vo_env`

```bash
cd /mnt/c/Users/seris/Downloads/SEM3/ComputerVision

source vo_env/bin/activate

python3 -m pip install --upgrade pip
python3 -m pip install opencv-python numpy matplotlib pyyaml
```

**Activate later (from anywhere):**
```bash
source /mnt/c/Users/seris/Downloads/SEM3/ComputerVision/vo_env/bin/activate
```


---

## 6) Run Basic Monocular VO (trajectory only)

Activate venv, then run `vo.py`.

```bash
 python3 vo.py
```

Expected behavior:
- prints loaded frame count
- prints intrinsic matrix `K`
- shows a 2D trajectory plot (scale unknown / arbitrary)

---

## 7) Run Robust VO

This version reduces skipped frames and logs match statistics.

```bash
 python3 vo_robust.py
```

Expected terminal output includes:
- `good=...` = good feature matches
- `inliers=...` = inliers after Essential matrix RANSAC
- `Skipped frames: 0` (in our run)

---

## 8) Run Sparse 3D Map (triangulated point cloud)

This creates a sparse 3D point cloud (monocular scale is arbitrary).

```bash
source /mnt/c/Users/seris/Downloads/SEM3/ComputerVision/vo_env/bin/activate

python3 "/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/monocular_vo/src/vo_sparse3d.py" \
  --images "/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/minicity_3lap_visual/minicity_3lap_visual/extracted/images" \
  --camera "/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/minicity_3lap_visual/minicity_3lap_visual/extracted/meta/camera_info.yaml" \
  --outdir "/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/monocular_vo/output"
```

### Sanity cleanup (presentation-quality visualization)
We filtered obvious garbage points before plotting:
- remove points with `Z <= 0`
- keep only points with `Z < percentile(95)`
- optionally clamp `|X|, |Y|` percentiles too

This does **not** change VO; it only improves the plot.

---

## 9) Outputs (what you should expect)

All outputs are written here:
`/mnt/c/Users/seris/Downloads/SEM3/ComputerVision/monocular_vo/output/`

Typical files:
- `trajectory.png`  
  2D VO trajectory (scale unknown).
- `trajectory.npy`  
  Saved trajectory array.
- `vo_stats.csv`  
  Per-frame stats (good matches, inliers, etc.).
- `matches_vs_time.png`  
  Plot of tracking quality over time (good matches vs inliers).
- `matches_viz/`  
  Visualization snapshots of matches at sample frames.
- `sparse_points.npy`  
  Saved 3D points (arbitrary scale).
- `sparse_points.png`  
  3D scatter plot of sparse points.

---



---

## Authors
- Sai Venkat Reddy Seri
- Soumith Reddy Asani
- Surya Prabhav Gurram
