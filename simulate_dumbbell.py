import matplotlib
matplotlib.use("TkAgg")

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from dumbbell import Dumbbell, integrate_step_rk2, draw_dumbbell


def main():
    dumbbell = Dumbbell(
        l1=1.0,
        l2=0.35,
        m1=2.0,
        m2=2.0
    )

    omega_body = np.array([9.0, 1.2, 0.0], dtype=float)
    dt = 0.02

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection='3d')

    def update(frame):
        nonlocal omega_body, dumbbell

        ax.cla()

        omega_body, dumbbell.Q = integrate_step_rk2(dumbbell, omega_body, dumbbell.Q, dt)
        draw_dumbbell(ax, dumbbell)

        ax.set_title(
            f"t = {frame * dt:.2f} s\n"
            f"omega = [{omega_body[0]:.2f}, {omega_body[1]:.2f}, {omega_body[2]:.2f}]"
        )

    anim = FuncAnimation(fig, update, frames=500, interval=30, repeat=True)
    plt.show()


if __name__ == "__main__":
    main()