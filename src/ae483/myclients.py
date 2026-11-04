"""Client code that you write."""

import time
import numpy as np
from ae483.clients import CrazyflieClient


class MyCrazyflieClient(CrazyflieClient):
    def move_smooth(self, p_inW_1, p_inW_2, yaw, v):
        print(f'Move smoothly from {p_inW_1} to {p_inW_2} at {v} meters / second')

        p_inW_1 = np.array(p_inW_1)
        p_inW_2 = np.array(p_inW_2)

        d = np.linalg.norm(p_inW_2 - p_inW_1)               # FIXME (A) — distance from p_inW_1 to p_inW_2
        dt = d/v              # FIXME (B) — time to travel that distance at speed v

        start_time = time.time()
        while True:
            t = time.time()

            while True:
                if (t < start_time): 
                    s = 0.
                    break
                elif (start_time <= t <= start_time + float(dt)):
                    s = (t - start_time)/dt
                    break
                else:
                    s = 1
                    break

            p_inW_des = (1-s)*p_inW_1 + s*p_inW_2   # FIXME (D) — desired position at time t

            self.cf.commander.send_position_setpoint(
                p_inW_des[0], p_inW_des[1], p_inW_des[2], yaw
            )

            if s >= 1:
                return
            else:
                time.sleep(0.1)