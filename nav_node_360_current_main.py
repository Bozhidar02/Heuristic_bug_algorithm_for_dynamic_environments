#!/usr/bin/env python3
# Current version!
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, PoseStamped


def yaw_from_quaternion(q):
    siny_cosp = 2 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
    return np.arctan2(siny_cosp, cosy_cosp)


def normalize_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# Laser-frame angular sectors contaminated by chassis returns, in degrees.
# Keep EMPTY for the real robot's unobstructed 360-degree lidar.
# If the Gazebo model returns its chassis in specific sectors, add ONLY the
# measured sectors here (example format: [(-180.0, 33.6)]).
LIDAR_IGNORED_ARCS_DEG = []

# Temporary physical-robot test target: this far ahead of the robot's
# initial pose, along its initial odometry heading. A live /goal_pose
# message will override this target.
TEST_GOAL_DISTANCE_M = 2.0
TEST_SPEED_MPS = 0.20  # Conservative initial speed for first physical tests.


class RobotState:
    """Values in meters / radians."""

    def __init__(self):
        self.pos = np.zeros(2)
        self.heading = 0.0

        # TODO: tune these to real robot + lidar
        self.speed = TEST_SPEED_MPS  # m/s; increase only after safe testing
        self.radius = 0.25  # m, robot footprint radius
        self.lidar_range = 6.0  # m, matches your lidar's max range
        self.lidar_rays = 0  # filled in from actual /scan size
        self.lidar_data = []  # list of (world_angle, dist, hit_xy)

        self.planning_turn_range = 0.75  # rad (~43 deg); reduce oscillatory heading jumps
        self.safety_margin = 0.2  # m, extra buffer added to radius
        self.prediction_time = 30  # steps lookahead
        self.candidate_angles = 21  # more candidates = better steering choices

        self.stuck = False
        self._pos_history = []
        self._heading_history = []

        self.mode = "navigate"  # always start in navigate
        self.goal_reacquire = False  # briefly aim at goal after wall-follow exits
        self.wall_follow_dir = 1
        self.wall_follow_steps = 0
        self.max_wall_follow_steps = 300
        self.wall_entry_goal_dist = None
        self._dead_end_cooldown = 0  # ticks before dead-end can fire again

        self.goal_blocked_steps = 0
        self.goal_path_blocked = False
        self.wall_blocked_required = 20  # 1.0 s at 10 Hz

        # Require several consecutive clear scans before leaving wall_follow.
        self.goal_clear_steps = 0
        self.goal_clear_required = 5


class NavNode(Node):
    def __init__(self):
        super().__init__('nav_node')

        self.robot = RobotState()
        self.goal = None
        self._test_goal_initialized = False
        self._visited_map = {}
        self._visited_cell_size = 0.3  # meters per grid cell; tune to your space

        self.control_dt = 0.1  # 10 Hz control loop
        self.max_angular_vel = 1.0  # rad/s cap on cmd_vel.angular.z

        self.create_subscription(LaserScan, '/scan', self._scan_cb, 10)
        self.create_subscription(Odometry, '/odom', self._odom_cb, 10)
        self.create_subscription(PoseStamped, '/goal_pose', self._goal_cb, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.create_timer(self.control_dt, self._control_tick)
        self._have_scan = False
        self._scan_coverage_deg = 0.0
        self._scan_geometry_logged = False
        self.get_logger().info(
            'nav_node started; if /goal_pose is not published, a test goal '
            f'{TEST_GOAL_DISTANCE_M:.1f} m ahead of the initial pose will be used'
        )

    # ---------------------------------------------------------------- callbacks
    def _odom_cb(self, msg):
        self.robot.pos = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])
        self.robot.heading = yaw_from_quaternion(msg.pose.pose.orientation)

        # If no external goal has arrived, create one 2 m ahead of the
        # robot's initial odometry pose. This avoids assuming that odom
        # starts at (0, 0) or that the robot initially faces +X.
        if self.goal is None:  # and not self._test_goal_initialized:
            forward = np.array([
                np.cos(self.robot.heading),
                np.sin(self.robot.heading),
            ])
            self.goal = self.robot.pos.copy() + TEST_GOAL_DISTANCE_M * forward
            # self._test_goal_initialized = True
            self.get_logger().warning(
                f'Using temporary test goal {self.goal} '
                f'({TEST_GOAL_DISTANCE_M:.1f} m ahead of initial pose). '
                'A message on /goal_pose will override it.'
            )

    def _goal_cb(self, msg):
        # External goals are expected to be expressed in the same odom frame
        # used by /odom, as in the existing navigation node.
        self.goal = np.array([msg.pose.position.x, msg.pose.position.y])
        # self._test_goal_initialized = True
        self.get_logger().info(f'external goal received on /goal_pose: {self.goal}')

    def _laser_angle_is_ignored(self, scan_angle):
        """Return True only for explicitly configured bad arcs in the laser frame.

        scan_angle is the raw LaserScan angle, relative to the lidar itself.
        The real robot uses an empty mask because its lidar has unobstructed 360-degree coverage.
        """
        for start_deg, end_deg in LIDAR_IGNORED_ARCS_DEG:
            start = float(normalize_angle(np.radians(start_deg)))
            end = float(normalize_angle(np.radians(end_deg)))
            a = float(normalize_angle(scan_angle))

            # Support both normal intervals (e.g. -30 to +30) and intervals
            # that wrap across -180/+180 (e.g. 150 to -150).
            if start <= end:
                if start <= a <= end:
                    return True
            elif a >= start or a <= end:
                return True

        return False

    def _scan_cb(self, msg):
        heading = self.robot.heading
        pos = self.robot.pos.copy()
        data = []

        self._scan_coverage_deg = float(
            np.degrees(abs(msg.angle_increment) * len(msg.ranges))
        )

        min_valid_range = max(float(msg.range_min), 0.0)
        max_valid_range = min(float(msg.range_max), self.robot.lidar_range)

        for i, r in enumerate(msg.ranges):
            # LaserScan +inf/NaN indicates no usable obstacle point for this
            # obstacle-point representation. It is not added to lidar_data.
            if not np.isfinite(r) or r <= 0.0:
                continue
            if r < min_valid_range or r > max_valid_range:
                continue

            angle_curr = msg.angle_min + i * msg.angle_increment

            if self._laser_angle_is_ignored(angle_curr):
                continue

            dist = float(r)
            world_angle = heading + angle_curr
            hit = pos + dist * np.array([np.cos(world_angle), np.sin(world_angle)])
            data.append((world_angle, dist, hit))

        self.robot.lidar_data = data
        # Keep beam coverage separate from the number of finite obstacle returns.
        self.robot.lidar_rays = len(msg.ranges)
        self._have_scan = True

        if not self._scan_geometry_logged:
            self.get_logger().info(
                f'/scan geometry: beams={len(msg.ranges)}, '
                f'angle_min={np.degrees(msg.angle_min):.1f} deg, '
                f'angle_max={np.degrees(msg.angle_max):.1f} deg, '
                f'coverage~{self._scan_coverage_deg:.1f} deg, '
                f'ignored_arcs={LIDAR_IGNORED_ARCS_DEG}'
            )
            if self._scan_coverage_deg < 350.0:
                self.get_logger().warn(
                    'The current /scan message is not a full 360-degree scan; '
                    'avoid assuming unseen directions are clear.'
                )
            self._scan_geometry_logged = True

    # ------------------------------------------------------------ ported logic
    def _choose_wall_follow_dir(self):
        robot = self.robot
        goal_dir = self.goal - robot.pos
        goal_dir /= max(np.linalg.norm(goal_dir), 1e-6)

        wall_normal = np.zeros(2)
        near = robot.lidar_range * 0.5
        for angle, dist, _ in robot.lidar_data:
            if dist < near:
                ray_dir = np.array([np.cos(angle), np.sin(angle)])
                wall_normal -= ray_dir * ((near - dist) / near)

        if np.linalg.norm(wall_normal) < 1e-6:
            return 1

        wall_normal /= np.linalg.norm(wall_normal)
        tangent_a = np.array([-wall_normal[1], wall_normal[0]])
        tangent_b = np.array([wall_normal[1], -wall_normal[0]])

        def openness_in_dir(tangent):
            total, count = 0.0, 0
            for a, d, _ in robot.lidar_data:
                if np.dot(np.array([np.cos(a), np.sin(a)]), tangent) > 0.5:
                    total += d
                    count += 1
            return total / count if count > 0 else 0.0

        open_a = openness_in_dir(tangent_a)
        open_b = openness_in_dir(tangent_b)
        score_a = np.dot(tangent_a, goal_dir) * 0.5 + (open_a / robot.lidar_range) * 0.5
        score_b = np.dot(tangent_b, goal_dir) * 0.5 + (open_b / robot.lidar_range) * 0.5
        return 1 if score_a >= score_b else -1

    def _visited_penalty(self, pos):
        cs = self._visited_cell_size
        cell = (int(pos[0] // cs), int(pos[1] // cs))
        count = self._visited_map.get(cell, 0)
        return -min(count * 1.5, 15.0)

    def _mark_visited(self):
        cs = self._visited_cell_size
        cell = (int(self.robot.pos[0] // cs), int(self.robot.pos[1] // cs))
        self._visited_map[cell] = self._visited_map.get(cell, 0) + 1

    def _detect_stuck(self, window=25, threshold=0.20):
        robot = self.robot
        robot._pos_history.append(robot.pos.copy())
        if len(robot._pos_history) > window:
            robot._pos_history.pop(0)

        if len(robot._pos_history) == window:
            displacement = np.linalg.norm(robot._pos_history[-1] - robot._pos_history[0])
            robot._heading_history.append(robot.heading)
            if len(robot._heading_history) > window:
                robot._heading_history.pop(0)
            if len(robot._heading_history) == window:
                sin_mean = np.mean([np.sin(h) for h in robot._heading_history])
                cos_mean = np.mean([np.cos(h) for h in robot._heading_history])
                heading_consistency = np.hypot(sin_mean, cos_mean)
                oscillating = heading_consistency < 0.3 and displacement < threshold * 3
                robot.stuck = displacement < threshold or oscillating
            else:
                robot.stuck = displacement < threshold
        else:
            robot.stuck = False

    def _wall_follow_direction(self):
        robot = self.robot
        wall_side_angle = robot.heading + (np.pi / 2) * (-robot.wall_follow_dir)

        wall_hits = []
        for angle, dist, hit in robot.lidar_data:
            angular_diff = abs(normalize_angle(angle - wall_side_angle))
            if angular_diff < np.radians(45) and dist < robot.lidar_range * 0.5:
                wall_hits.append(hit)

        if len(wall_hits) >= 2:
            pts = np.array(wall_hits)
            centroid = pts.mean(axis=0)
            centered = pts - centroid
            _, _, Vt = np.linalg.svd(centered, full_matrices=False)
            wall_tangent = Vt[0]

            intended_tangent_angle = (
                    wall_side_angle + (np.pi / 2) * robot.wall_follow_dir
            )
            intended = np.array(
                [np.cos(intended_tangent_angle), np.sin(intended_tangent_angle)]
            )

            if np.dot(wall_tangent, intended) < 0:
                wall_tangent = -wall_tangent

            desired = wall_tangent.copy()
        else:
            # No wall nearby: temporarily steer toward the goal.
            goal_dir = self.goal - robot.pos
            goal_dist = np.linalg.norm(goal_dir)
            if goal_dist > 1e-6:
                desired = goal_dir / goal_dist

                # The wall-follow state machine decides when to exit.
                # Do not switch modes from inside this steering function!
                if self._direct_goal_path_clear():
                    return desired
            else:
                desired = np.array(
                    [np.cos(robot.heading), np.sin(robot.heading)]
                )

        ahead_cone = np.radians(25)
        fwd_dists, side_dists = [], []

        for angle, dist, _ in robot.lidar_data:
            fwd_diff = abs(normalize_angle(angle - robot.heading))
            side_diff = abs(normalize_angle(angle - wall_side_angle))

            if fwd_diff < ahead_cone:
                fwd_dists.append(dist)
            if side_diff < np.radians(30):
                side_dists.append(dist)

        if fwd_dists and side_dists:
            fwd_clear = min(fwd_dists)
            side_clear = np.mean(side_dists)

            ridge_threshold = robot.radius * 3.5
            wall_still_present = side_clear < robot.lidar_range * 0.7

            if fwd_clear < ridge_threshold and wall_still_present:
                outward_angle = wall_side_angle + np.pi
                outward = np.array(
                    [np.cos(outward_angle), np.sin(outward_angle)]
                )
                step_strength = np.clip(
                    1.0 - fwd_clear / max(ridge_threshold, 1e-6),
                    0.0,
                    1.0,
                )

                desired = (
                        desired * (1 - step_strength * 0.6)
                        + outward * (step_strength * 0.6)
                )
                mag = np.linalg.norm(desired)
                if mag > 1e-6:
                    desired /= mag

        # Do NOT update robot.heading here. It is the measured odometry state.
        return desired

    def _align_to_wall(self):
        robot = self.robot

        goal_vector = self.goal - robot.pos
        goal_dist = np.linalg.norm(goal_vector)

        if goal_dist < 1e-6:
            return np.zeros(2), True

        goal_angle = np.arctan2(goal_vector[1], goal_vector[0])

        # Only consider obstacles in the direction we need to travel.
        # Side and rear obstacles must not determine the alignment.
        GOAL_CONE = np.radians(60)
        MAX_WALL_RANGE = min(2.5, robot.lidar_range * 0.6)

        goal_hits = [
            (angle, dist, hit)
            for angle, dist, hit in robot.lidar_data
            if (
                    abs(normalize_angle(angle - goal_angle)) < GOAL_CONE
                    and dist < MAX_WALL_RANGE
            )
        ]

        # No reliable obstacle surface in the goal direction.
        # Do not declare alignment based on unrelated side hits.
        if len(goal_hits) < 5:
            desired = np.array([
                np.cos(robot.heading),
                np.sin(robot.heading)
            ])
            self.get_logger().warn(
                'Wall align: insufficient goal-facing wall points',
                throttle_duration_sec=2.0,
            )
            return desired, False

        # Focus the fit on the nearest surface in the goal corridor.
        # This reduces the chance of fitting a second, unrelated object.
        nearest_dist = min(dist for _, dist, _ in goal_hits)

        wall_hits = [
            (angle, dist, hit)
            for angle, dist, hit in goal_hits
            if dist <= nearest_dist + 0.45
        ]

        if len(wall_hits) < 5:
            desired = np.array([
                np.cos(robot.heading),
                np.sin(robot.heading)
            ])
            return desired, False

        # Make sure the selected points span a meaningful section
        # of the scan rather than a tiny group of neighbouring returns.
        hit_angles = [
            normalize_angle(angle - goal_angle)
            for angle, _, _ in wall_hits
        ]

        angular_span = max(hit_angles) - min(hit_angles)

        if angular_span < np.radians(12):
            return np.array([
                np.cos(robot.heading),
                np.sin(robot.heading)
            ]), False

        # Fit a line to the selected goal-blocking surface.
        pts = np.array([hit for _, _, hit in wall_hits])
        centroid = pts.mean(axis=0)
        centered = pts - centroid

        _, _, Vt = np.linalg.svd(centered, full_matrices=False)

        wall_tangent = Vt[0]
        wall_normal = Vt[1]

        # Reject a poor line fit. This helps prevent a collection of
        # unrelated obstacle points from being treated as one wall.
        fit_error = np.sqrt(np.mean((centered @ wall_normal) ** 2))

        if fit_error > 0.15:
            self.get_logger().warn(
                f'Wall align: unreliable wall fit ({fit_error:.2f} m)',
                throttle_duration_sec=2.0,
            )
            return np.array([
                np.cos(robot.heading),
                np.sin(robot.heading)
            ]), False

        # Orient along the wall in the direction that best supports
        # progress toward the goal. If the tangent is almost perpendicular
        # to the goal direction, preserve the current forward orientation.
        goal_direction = goal_vector / goal_dist
        tangent_goal_dot = np.dot(wall_tangent, goal_direction)

        current_forward = np.array([
            np.cos(robot.heading),
            np.sin(robot.heading)
        ])

        if abs(tangent_goal_dot) > 0.15:
            if tangent_goal_dot < 0:
                wall_tangent = -wall_tangent
        elif np.dot(wall_tangent, current_forward) < 0:
            wall_tangent = -wall_tangent

        desired_heading = np.arctan2(
            wall_tangent[1],
            wall_tangent[0]
        )

        heading_error = normalize_angle(
            desired_heading - robot.heading
        )

        desired = np.array([
            np.cos(desired_heading),
            np.sin(desired_heading)
        ])

        aligned = abs(heading_error) < np.radians(8)

        self.get_logger().info(
            f'Wall align: goal_hits={len(goal_hits)} '
            f'fit_hits={len(wall_hits)} '
            f'span={np.degrees(angular_span):.1f}deg '
            f'fit_error={fit_error:.3f}m '
            f'heading_error={np.degrees(heading_error):.1f}deg',
            throttle_duration_sec=1.0,
        )

        return desired, aligned

    def _detect_dead_end(self):
        robot = self.robot

        # Cooldown prevents flipping direction every single tick
        if robot._dead_end_cooldown > 0:
            robot._dead_end_cooldown -= 1
            return False

        if not robot.lidar_data:
            return False

        # Calibrated for meters: blocked = obstacle closer than robot diameter + buffer
        close_thresh = robot.radius * 2.5  # ~0.625m

        def avg_dist_in_cone(center_angle, half_width):
            dists = [dist for angle, dist, _ in robot.lidar_data
                     if abs(normalize_angle(angle - center_angle)) < half_width]
            return np.mean(dists) if dists else robot.lidar_range

        ahead_dist = avg_dist_in_cone(robot.heading, np.radians(30))
        wall_side = robot.heading + (np.pi / 2) * (-robot.wall_follow_dir)
        side_dist = avg_dist_in_cone(wall_side, np.radians(30))

        is_dead_end = ahead_dist < close_thresh and side_dist < close_thresh
        if is_dead_end:
            robot._dead_end_cooldown = 30  # ~3s at 10Hz before it can fire again
        return is_dead_end

    def _collides(self, pos, radius):
        """Approximate collision check using the current laser scan.

        Each valid lidar return is treated as an obstacle boundary point, but
        we also inflate each return angularly so a trajectory cannot sneak
        between adjacent laser beams.
        """
        if not self.robot.lidar_data:
            return False

        robot = self.robot
        rel = np.asarray(pos) - robot.pos
        candidate_dist = np.linalg.norm(rel)
        if candidate_dist < 1e-6:
            return False

        candidate_angle = np.arctan2(rel[1], rel[0])

        for angle, dist, hit in robot.lidar_data:
            # Point-in-inflated-obstacle test.
            if np.linalg.norm(np.asarray(pos) - hit) < radius:
                return True

            # Angularly inflate the beam by the obstacle radius. This makes
            # sparse scans behave much better around box-like obstacles.
            angular_radius = np.arctan2(radius, max(dist, 0.05))
            if abs(normalize_angle(candidate_angle - angle)) <= angular_radius:
                # The obstacle boundary is at 'dist' along this ray. If the
                # candidate center reaches that boundary, the footprint would
                # intersect the obstacle.
                if dist <= candidate_dist + radius:
                    return True

        return False

    def _choose_best_direction(self):
        robot = self.robot
        goal_vector = self.goal - robot.pos
        goal_dist = np.linalg.norm(goal_vector)
        if goal_dist < 1e-6:
            return np.zeros(2)

        goal_direction = goal_vector / goal_dist

        # In open space, go directly to the goal.
        if not robot.lidar_data:
            return goal_direction

        lidar_dirs = np.array(
            [[np.cos(a), np.sin(a)] for a, _, _ in robot.lidar_data],
            dtype=float,
        )
        lidar_dists = np.array([d for _, d, _ in robot.lidar_data], dtype=float)

        # Keep the local search around the current orientation, but also test
        # headings around the goal bearing. Otherwise a goal more than
        # planning_turn_range away can remain unreachable to the planner even
        # when the robot is physically able to turn toward it.
        local_deltas = np.linspace(
            -robot.planning_turn_range,
            robot.planning_turn_range,
            robot.candidate_angles,
        )
        goal_heading = np.arctan2(goal_direction[1], goal_direction[0])
        goal_offsets = np.linspace(-np.radians(60), np.radians(60), 9)
        candidate_headings = [normalize_angle(robot.heading + d) for d in local_deltas]
        candidate_headings.extend(
            normalize_angle(goal_heading + offset) for offset in goal_offsets
        )
        # Deduplicate headings after angle wrapping to avoid repeated simulations.
        candidate_headings = list({round(float(h), 5): float(h) for h in candidate_headings}.values())

        best_score = -np.inf
        best_direction = None
        best_heading = robot.heading

        for candidate_heading in candidate_headings:
            delta = normalize_angle(candidate_heading - robot.heading)
            direction = np.array(
                [np.cos(candidate_heading), np.sin(candidate_heading)],
                dtype=float,
            )

            # Forward simulate the robot footprint.
            simulated_pos = robot.pos.copy()
            collision = False
            for _ in range(robot.prediction_time):
                simulated_pos += direction * robot.speed * self.control_dt
                if self._collides(
                        simulated_pos,
                        robot.radius + robot.safety_margin,
                ):
                    collision = True
                    break

            if collision:
                continue

            alignment = float(np.dot(direction, goal_direction))
            progress = -np.linalg.norm(self.goal - simulated_pos)
            smoothness = -abs(delta)
            continuity = -abs(
                normalize_angle(candidate_heading - robot.heading)
            )

            # Bound the clearance penalty so one small object represented by
            # many adjacent lidar beams does not overwhelm goal progress.
            # Use the nearest return roughly in the candidate's forward sector
            # rather than summing every beam (which scales with lidar density).
            alignments_to_rays = lidar_dirs @ direction
            mask = (
                    (alignments_to_rays > 0.70)
                    & (lidar_dists < 1.5)
            )

            if mask.any():
                nearest_aligned = float(np.min(lidar_dists[mask]))
                clearance = -1.0 / max(nearest_aligned, 0.25)
            else:
                clearance = 0.0

            score = (
                    alignment * 300.0
                    + progress * 3.0
                    + smoothness * 8.0
                    + clearance * 18.0
                    + continuity * 60.0
                    + self._visited_penalty(simulated_pos)
            )

            if score > best_score:
                best_score = score
                best_direction = direction
                best_heading = candidate_heading

        if best_direction is None:
            self.get_logger().warn(
                'All candidate paths blocked — using gap finder',
                throttle_duration_sec=2.0,
            )
            gap_width, gap_center_angle = self._find_widest_gap()
            if gap_width > np.radians(25):
                gap_error = normalize_angle(gap_center_angle - robot.heading)

                # Do not let the emergency gap finder command a huge
                # instantaneous turn. Keep it consistent with the normal planner.
                gap_error = np.clip(
                    gap_error,
                    -robot.planning_turn_range,
                    robot.planning_turn_range
                )

                best_heading = normalize_angle(robot.heading + gap_error)

                best_direction = np.array([
                    np.cos(best_heading),
                    np.sin(best_heading)
                ])
            else:
                self.get_logger().warn(
                    'No useful gap found — stopping',
                    throttle_duration_sec=2.0,
                )
                return np.zeros(2)

        # IMPORTANT: do not write best_heading into robot.heading.
        # robot.heading must remain the measured odometry heading so the
        # control loop can calculate a real angular velocity command.
        return best_direction

    def _find_widest_gap(self):
        robot = self.robot

        if not robot.lidar_data:
            goal_dir = self.goal - robot.pos
            dist = np.linalg.norm(goal_dir)
            if dist > 1e-6:
                return 2 * np.pi, np.arctan2(goal_dir[1], goal_dir[0])
            return 2 * np.pi, robot.heading

        close_range = robot.lidar_range * 0.5
        obstacle_angles = sorted(
            normalize_angle(angle)
            for angle, dist, _ in robot.lidar_data
            if dist < close_range
        )

        if not obstacle_angles:
            goal_dir = self.goal - robot.pos
            dist = np.linalg.norm(goal_dir)
            if dist > 1e-6:
                return 2 * np.pi, np.arctan2(goal_dir[1], goal_dir[0])
            return 2 * np.pi, robot.heading

        gaps = []

        # Consecutive gaps.
        for a, b in zip(obstacle_angles, obstacle_angles[1:]):
            width = b - a
            center = a + width / 2.0
            gaps.append((width, normalize_angle(center)))

        # Wrap-around gap from the last ray through +pi/-pi to the first.
        wrap_width = (obstacle_angles[0] + 2 * np.pi) - obstacle_angles[-1]
        wrap_center = obstacle_angles[-1] + wrap_width / 2.0
        gaps.append((wrap_width, normalize_angle(wrap_center)))

        return max(gaps, key=lambda x: x[0])

    # ------------------------------------------------------- state machine

    def _obstacle_is_wall_like(self):
        robot = self.robot
        goal_vector = self.goal - robot.pos
        if np.linalg.norm(goal_vector) < 1e-6:
            return False
        goal_angle = np.arctan2(goal_vector[1], goal_vector[0])

        goal_corridor_hits = []
        for angle, dist, _ in robot.lidar_data:
            relative_angle = normalize_angle(angle - goal_angle)
            # Consider nearby returns surrounding the direction we actually
            # need to travel, even if the robot is currently facing elsewhere.
            if abs(relative_angle) > np.radians(65):
                continue
            if dist < min(2.0, robot.lidar_range):
                goal_corridor_hits.append(relative_angle)

        if len(goal_corridor_hits) < 8:
            return False

        angular_span = max(goal_corridor_hits) - min(goal_corridor_hits)
        return angular_span > np.radians(50)

    def _direct_goal_path_clear(self):
        """Check the whole straight segment to the goal using the current scan."""
        robot = self.robot
        goal_vector = self.goal - robot.pos
        goal_dist = float(np.linalg.norm(goal_vector))

        if goal_dist < 1e-6:
            return True
        if not robot.lidar_data:
            return True

        direction = goal_vector / goal_dist
        # Use short spatial steps so the check accounts for the full inflated
        # footprint instead of looking only prediction_time (about 0.6m) ahead.
        travel_step = max(min(robot.speed * self.control_dt, 0.05), 0.01)
        steps = int(np.ceil(goal_dist / travel_step))
        clearance_radius = robot.radius + robot.safety_margin

        for i in range(1, steps + 1):
            distance_along = min(i * travel_step, goal_dist)
            simulated_pos = robot.pos + direction * distance_along
            if self._collides(simulated_pos, clearance_radius):
                return False

        return True

    def _update_robot(self):
        robot = self.robot

        # A scan is required, but it is valid for it to contain zero obstacle
        # returns (i.e. open space).
        if self.goal is None:
            return None

        goal_dist = np.linalg.norm(self.goal - robot.pos)
        if goal_dist <= robot.radius:
            self.get_logger().info('Goal reached!')
            return np.zeros(2)

        self._detect_stuck()
        self._mark_visited()

        if robot.mode == "navigate":

            # After wall-following, reacquire the goal bearing directly rather
            # than asking the local planner to turn only within its limited
            # +/- planning_turn_range around the old wall-follow heading.
            # Keep this temporary and only use it while the goal corridor is clear.
            if robot.goal_reacquire:
                goal_vector = self.goal - robot.pos
                goal_dist = np.linalg.norm(goal_vector)
                corridor_clear = (
                        goal_dist > 1e-6
                        and self._direct_goal_path_clear()
                )
                robot.goal_path_blocked = not corridor_clear

                if corridor_clear:
                    goal_direction = goal_vector / goal_dist
                    goal_heading = np.arctan2(goal_direction[1], goal_direction[0])
                    goal_heading_error = abs(
                        normalize_angle(goal_heading - robot.heading)
                    )

                    # Stay in recovery until the robot is facing the goal.
                    if goal_heading_error > np.radians(12):
                        robot.stuck = False
                        return goal_direction

                # If aligned, or if the goal corridor is blocked, resume the
                # ordinary obstacle-aware local planner.
                robot.goal_reacquire = False

            path_clear = self._direct_goal_path_clear()
            robot.goal_path_blocked = not path_clear

            if path_clear:
                # Goal direction has priority whenever the full straight
                # corridor is clear. Do not let continuity/clearance terms in
                # the local heuristic pull the robot into an unnecessary arc.
                robot.goal_blocked_steps = 0
                robot.stuck = False
                goal_vector = self.goal - robot.pos
                goal_dist = np.linalg.norm(goal_vector)
                return goal_vector / max(goal_dist, 1e-6)

            robot.goal_blocked_steps += 1

            # A blocked direct corridor activates local avoidance. Keep using
            # the existing heuristic for small/isolated obstacles.
            direction = self._choose_best_direction()

            # Escalate to BUG-style wall handling only if a broad wall-like
            # obstruction has persistently blocked the goal corridor, or the
            # robot is stuck against such an obstruction.
            wall_is_like = self._obstacle_is_wall_like()
            wall_condition = (
                    wall_is_like
                    and robot.goal_blocked_steps >= robot.wall_blocked_required
            )
            stuck_wall_condition = robot.stuck and wall_is_like

            if wall_condition or stuck_wall_condition:
                self.get_logger().info(
                    'Persistent wall-like obstacle — switching to wall_align'
                )

                robot.mode = "wall_align"
                robot.wall_follow_steps = 0
                robot.wall_follow_dir = self._choose_wall_follow_dir()
                robot.stuck = False
                robot.goal_blocked_steps = 0
                robot._pos_history.clear()
                robot._heading_history.clear()

                return self._align_to_wall()[0]

            # Otherwise stay in normal navigation.
            robot.stuck = False
            return direction
        # ── WALL ALIGN ───────────────────────────────────────────────────────
        elif robot.mode == "wall_align":
            robot.stuck = False
            robot._pos_history.clear()
            robot._heading_history.clear()

            desired, aligned = self._align_to_wall()
            if aligned:
                self.get_logger().info(
                    'Wall aligned — switching to wall_follow'
                )
                robot.mode = "wall_follow"
                robot.wall_entry_goal_dist = np.linalg.norm(
                    self.goal - robot.pos
                )
                robot.wall_follow_steps = 0

            return desired

        # ── WALL FOLLOW ──────────────────────────────────────────────────────
        elif robot.mode == "wall_follow":
            robot.wall_follow_steps += 1
            robot.stuck = False

            if self._detect_dead_end():
                self.get_logger().info('Dead end detected — flipping wall follow direction')
                robot.wall_follow_dir *= -1
                robot.wall_follow_steps = 0
                robot.goal_clear_steps = 0
                robot._pos_history.clear()
                robot._heading_history.clear()

            MIN_WALL_STEPS = 10

            # A single clear scan is not enough. Require consecutive
            # clear scans before resuming direct goal navigation.
            if self._direct_goal_path_clear():
                robot.goal_clear_steps += 1
            else:
                robot.goal_clear_steps = 0

            can_exit = (
                    robot.wall_follow_steps > MIN_WALL_STEPS
                    and robot.goal_clear_steps >= robot.goal_clear_required
            )

            if can_exit:  # and self._direct_goal_path_clear():
                self.get_logger().info(
                    'Path to goal clear — resuming navigate and reacquiring goal'
                )
                robot.mode = "navigate"
                robot.goal_reacquire = True
                robot._pos_history.clear()
                robot._heading_history.clear()
                goal_vector = self.goal - robot.pos
                goal_dist = np.linalg.norm(goal_vector)
                if goal_dist > 1e-6 and self._direct_goal_path_clear():
                    return goal_vector / goal_dist
                robot.goal_reacquire = False
                return self._choose_best_direction()

            # if robot.wall_follow_steps > robot.max_wall_follow_steps: /// OLD SECTION ---------------------
            #     self.get_logger().info('Max wall follow steps hit — resuming navigate')
            #     robot.mode = "navigate"
            #     robot.goal_reacquire = True
            #     robot._pos_history.clear()
            #     robot._heading_history.clear()
            #     goal_vector = self.goal - robot.pos
            #     goal_dist = np.linalg.norm(goal_vector)
            #     if goal_dist > 1e-6 and self._direct_goal_path_clear():
            #         return goal_vector / goal_dist
            #     robot.goal_reacquire = False
            #     return self._choose_best_direction() ------------------------------------
            if robot.wall_follow_steps >= robot.max_wall_follow_steps:
                self.get_logger().warn(
                    'Wall-follow step limit reached, but goal path is '
                    'still blocked — continuing wall-follow instead '
                    'of abandoning the goal',
                    throttle_duration_sec=5.0,
                )
                robot.wall_follow_steps = 0

            return self._wall_follow_direction()

        return None

    # --------------------------------------------------- control tick
    def _control_tick(self):
        if self.goal is None or not self._have_scan:
            self.get_logger().info(
                'waiting: no goal or no scan message',
                throttle_duration_sec=3.0,
            )
            return

        direction = self._update_robot()

        # Log state every second so we can see what the algorithm is deciding
        desired_heading_for_log = (
            np.arctan2(direction[1], direction[0])
            if direction is not None and np.linalg.norm(direction) > 1e-6
            else None
        )

        self.get_logger().info(
            f'mode={self.robot.mode} stuck={self.robot.stuck} '
            f'goal_reacquire={self.robot.goal_reacquire} '
            f'goal_path_blocked={self.robot.goal_path_blocked} '
            f'blocked_steps={self.robot.goal_blocked_steps} '
            f'pos=({self.robot.pos[0]:.2f},{self.robot.pos[1]:.2f}) '
            f'goal=({self.goal[0]:.2f},{self.goal[1]:.2f}) '
            f'dist={np.linalg.norm(self.goal - self.robot.pos):.2f}m '
            f'dir_norm={np.linalg.norm(direction) if direction is not None else 0.0:.2f} '
            f'desired_heading={desired_heading_for_log if desired_heading_for_log is not None else "None"} '
            f'scan_beams={self.robot.lidar_rays} obstacle_hits={len(self.robot.lidar_data)}',
            throttle_duration_sec=1.0
        )

        cmd = Twist()
        if direction is None or np.linalg.norm(direction) < 1e-6:
            self.cmd_pub.publish(cmd)
            return

        # Compute desired heading from direction vector, find turn needed
        desired_heading = np.arctan2(direction[1], direction[0])
        heading_error = normalize_angle(desired_heading - self.robot.heading)
        angular = np.clip(heading_error / self.control_dt, -self.max_angular_vel, self.max_angular_vel)

        # Reduce forward speed during sharp turns. Near a quarter-turn, pivot
        # more than drive forward; this better matches the planner's heading
        # choice and reduces the tendency to describe circles around the goal.
        turn_factor = float(np.clip(1.0 - abs(heading_error) / (np.pi / 2.0), 0.0, 1.0))

        # Proactive slowdown based on nearest obstacle ahead
        stopping_distance = 1.2
        min_dist_floor = self.robot.radius + self.robot.safety_margin
        forward_cone = np.radians(40)
        ahead_dists = [
            dist for angle, dist, _ in self.robot.lidar_data
            if abs(normalize_angle(angle - self.robot.heading)) < forward_cone
        ]
        if ahead_dists:
            nearest = min(ahead_dists)
            clearance_factor = np.clip(
                (nearest - min_dist_floor) / max(stopping_distance - min_dist_floor, 1e-6),
                0.2, 1.0,
            )
        else:
            clearance_factor = 1.0

        linear = self.robot.speed * turn_factor * clearance_factor

        # During goal reacquisition, face the target first instead of drawing
        # a broad arc while still carrying the old wall-follow orientation.
        if self.robot.goal_reacquire and abs(heading_error) > np.radians(20):
            linear = 0.0

        cmd.linear.x = float(0.0 if self.robot.mode == "wall_align" else linear)
        cmd.angular.z = float(angular)
        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = NavNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_pub.publish(Twist())  # stop on exit
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
