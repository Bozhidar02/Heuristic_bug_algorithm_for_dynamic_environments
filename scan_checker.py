
#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


class ScanChecker(Node):
    def __init__(self):
        super().__init__('scan_checker')

        self.received_scan = False

        self.sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.callback,
            10
        )

        self.get_logger().info('Waiting for LiDAR data on /scan...')

    def callback(self, msg):
        if self.received_scan:
            return

        self.received_scan = True

        invalid = [
            i for i, r in enumerate(msg.ranges)
            if r == float('inf') or r == 0.0
        ]

        self.get_logger().info(
            f'Received LiDAR scan: {len(msg.ranges)} rays'
        )
        self.get_logger().info(
            f'Inf/zero readings: {len(invalid)}/{len(msg.ranges)}'
        )
        self.get_logger().info(
            f'Angle min: {msg.angle_min:.3f} rad, '
            f'max: {msg.angle_max:.3f} rad, '
            f'increment: {msg.angle_increment:.5f} rad'
        )
        self.get_logger().info(
            f'Range limits: {msg.range_min:.2f} to '
            f'{msg.range_max:.2f} m'
        )


def main():
    rclpy.init()
    node = ScanChecker()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
