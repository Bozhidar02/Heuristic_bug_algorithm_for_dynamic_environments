#!/usr/bin/env python3
"""
Publishes a moving target on /goal_pose so nav_node has a goal that isn't
static. This stands in for "the robot follows a moving target" until you
have a real tracked target (a person, a leader robot, an AprilTag, etc).

Edit WAYPOINTS to whatever path suits your test world in Gazebo.
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SpawnEntity

WAYPOINTS = [
    (2.0, 0.0),
    (2.0, 2.0),
    (0.0, 2.0),
    (0.0, 0.0),
]
SWITCH_EVERY_SEC = 8.0
GOAL_MODEL_NAME = 'moving_goal'

GOAL_MODEL_SDF = '''
<sdf version="1.6">
  <model name="moving_goal">
    <static>false</static>

    <link name="goal_link">

      <gravity>false</gravity>

      <inertial>
        <mass>0.01</mass>
        <inertia>
          <ixx>0.0001</ixx>
          <iyy>0.0001</iyy>
          <izz>0.0001</izz>
          <ixy>0.0</ixy>
          <ixz>0.0</ixz>
          <iyz>0.0</iyz>
        </inertia>
      </inertial>

      <visual name="goal_visual">
        <geometry>
          <sphere>
            <radius>0.15</radius>
          </sphere>
        </geometry>

        <material>
          <ambient>1.0 0.0 0.0 1.0</ambient>
          <diffuse>1.0 0.0 0.0 1.0</diffuse>
          <specular>0.5 0.5 0.5 1.0</specular>
          <emissive>0.3 0.0 0.0 1.0</emissive>
        </material>
      </visual>

    </link>
  </model>
</sdf>
'''

class MovingGoalPublisher(Node):
    def __init__(self):
        super().__init__('moving_goal_publisher')

        self.pub = self.create_publisher(
            PoseStamped,
            '/goal_pose',
            10
        )

        self.model_state_pub = self.create_publisher(
            ModelState,
            '/gazebo/set_model_state',
            10
        )

        self.spawn_client = self.create_client(
            SpawnEntity,
            '/spawn_entity'
        )

        self.index = 0
        self.goal_spawned = False

        self.create_timer(SWITCH_EVERY_SEC, self._advance)
        self.create_timer(0.1, self._publish_current)
        self.create_timer(1.0, self._ensure_goal_model)

        self.get_logger().info('moving_goal_publisher started')

    def _ensure_goal_model(self):
        if self.goal_spawned:
            return

        if not self.spawn_client.service_is_ready():
            return

        request = SpawnEntity.Request()
        request.name = GOAL_MODEL_NAME
        request.xml = GOAL_MODEL_SDF
        request.robot_namespace = ''
        request.reference_frame = 'world'

        # Start at the first waypoint.
        x, y = WAYPOINTS[self.index]
        request.initial_pose.position.x = x
        request.initial_pose.position.y = y
        request.initial_pose.position.z = 0.15
        request.initial_pose.orientation.w = 1.0

        future = self.spawn_client.call_async(request)
        future.add_done_callback(self._spawn_done)

        self.goal_spawned = True

    def _spawn_done(self, future):
        try:
            response = future.result()

            if response.success:
                self.get_logger().info(
                    f'Gazebo goal marker spawned: {GOAL_MODEL_NAME}'
                )
            else:
                self.get_logger().error(
                    f'Failed to spawn goal marker: {response.status_message}'
                )
                self.goal_spawned = False

        except Exception as exc:
            self.get_logger().error(
                f'Goal marker spawn failed: {exc}'
            )
            self.goal_spawned = False

    def _advance(self):
        self.index = (self.index + 1) % len(WAYPOINTS)
        self.get_logger().info(f'advancing goal to waypoint {self.index}: {WAYPOINTS[self.index]}')

    def _publish_current(self):
        x, y = WAYPOINTS[self.index]

        # ---------------------------------------------------------
        # ROS goal used by the navigation algorithm
        # ---------------------------------------------------------
        msg = PoseStamped()
        msg.header.frame_id = 'odom'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.orientation.w = 1.0

        self.pub.publish(msg)

        # ---------------------------------------------------------
        # Visible Gazebo goal marker
        # ---------------------------------------------------------
        if self.goal_spawned:
            state = ModelState()

            state.model_name = GOAL_MODEL_NAME
            state.reference_frame = 'world'

            state.pose.position.x = x
            state.pose.position.y = y
            state.pose.position.z = 0.15
            state.pose.orientation.w = 1.0

            self.model_state_pub.publish(state)

def main(args=None):
    rclpy.init(args=args)
    node = MovingGoalPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
