import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q)


def rotate_points(q: np.ndarray, points: np.ndarray) -> np.ndarray:
    # points shape: (N, 3)
    out = np.zeros_like(points, dtype=float)
    qc = quat_conj(q)
    for i, p in enumerate(points):
        qp = np.array([0.0, p[0], p[1], p[2]])
        qr = quat_mul(quat_mul(q, qp), qc)
        out[i] = qr[1:]
    return out


class Dumbbell:
    """
    Гантель из двух кубических утяжелителей на одной оси x.

    Параметры:
    l1 -- расстояние от центра массы левого/правого груза до геометрического центра гантели
    l2 -- длина ребра квадратного (кубического) утяжелителя
    m1, m2 -- массы левого и правого утяжелителей
    """

    def __init__(self, l1: float, l2: float, m1: float, m2: float):
        self.l1 = float(l1)
        self.l2 = float(l2)
        self.m1 = float(m1)
        self.m2 = float(m2)

        self.total_mass = self.m1 + self.m2

        # Центры утяжелителей в связанной системе до смещения к центру масс
        x_left_geom = -self.l1
        x_right_geom = self.l1
        x_cm = (self.m1 * x_left_geom + self.m2 * x_right_geom) / self.total_mass

        self.com_local = np.array([x_cm, 0.0, 0.0])

        # После переноса начала координат в центр масс
        self.left_center = np.array([x_left_geom - x_cm, 0.0, 0.0])
        self.right_center = np.array([x_right_geom - x_cm, 0.0, 0.0])

        # Главные моменты инерции относительно центра масс.
        # Для куба со стороной a: I_center = (1/6) m a^2 вдоль любой оси.
        a = self.l2
        I_cube_1 = (self.m1 * a * a) / 6.0
        I_cube_2 = (self.m2 * a * a) / 6.0
        d1 = abs(self.left_center[0])
        d2 = abs(self.right_center[0])

        # Ось x вдоль ручки — главная ось симметрии.
        self.A = I_cube_1 + I_cube_2
        self.B = I_cube_1 + self.m1 * d1 * d1 + I_cube_2 + self.m2 * d2 * d2
        self.C = self.B

        # Мировое положение центра масс и ориентация тела
        self.r_c = np.zeros(3, dtype=float)
        self.Q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

        self.handle_radius = 0.08 * self.l2
        self._local_points = self._build_local_points()

    def _cube_vertices(self, center: np.ndarray) -> np.ndarray:
        a = self.l2 / 2.0
        sx = [-a, a]
        sy = [-a, a]
        sz = [-a, a]
        pts = []
        for x in sx:
            for y in sy:
                for z in sz:
                    pts.append(center + np.array([x, y, z]))
        return np.array(pts, dtype=float)

    def _build_local_points(self) -> dict:
        left = self._cube_vertices(self.left_center)
        right = self._cube_vertices(self.right_center)
        handle = np.array([self.left_center, self.right_center], dtype=float)
        return {
            "left": left,
            "right": right,
            "handle": handle,
            "com": np.zeros((1, 3), dtype=float),
        }

    def get_world_geometry(self) -> dict:
        geom = {}
        for key, pts in self._local_points.items():
            geom[key] = rotate_points(self.Q, pts) + self.r_c
        return geom

    @property
    def principal_inertia(self) -> np.ndarray:
        return np.array([self.A, self.B, self.C], dtype=float)


def _cube_faces(vertices: np.ndarray):
    # Индексы для вершин, сгенерированных вложенными циклами x-y-z
    faces = [
        [0, 1, 3, 2],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [0, 2, 6, 4],
        [1, 3, 7, 5],
    ]
    return [[vertices[i] for i in face] for face in faces]


def draw_dumbbell(ax, dumbbell: Dumbbell):
    ax.clear()
    geom = dumbbell.get_world_geometry()

    left_faces = _cube_faces(geom["left"])
    right_faces = _cube_faces(geom["right"])

    left_poly = Poly3DCollection(left_faces, alpha=0.45, edgecolor="black")
    right_poly = Poly3DCollection(right_faces, alpha=0.45, edgecolor="black")
    left_poly.set_facecolor("lightgray")
    right_poly.set_facecolor("silver")
    ax.add_collection3d(left_poly)
    ax.add_collection3d(right_poly)

    h = geom["handle"]
    ax.plot(h[:, 0], h[:, 1], h[:, 2], linewidth=4, color="saddlebrown")

    c = geom["com"][0]
    ax.scatter([c[0]], [c[1]], [c[2]], color="red", s=40, label="центр масс")

    # Масштабирование осей
    all_pts = np.vstack([geom["left"], geom["right"], geom["handle"], geom["com"]])
    mins = all_pts.min(axis=0)
    maxs = all_pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    radius = max(1.2 * np.max(maxs - mins), dumbbell.l1 * 2.8)
    if radius == 0:
        radius = 1.0

    ax.set_xlim(center[0] - radius / 2, center[0] + radius / 2)
    ax.set_ylim(center[1] - radius / 2, center[1] + radius / 2)
    ax.set_zlim(center[2] - radius / 2, center[2] + radius / 2)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Свободное вращение гантели")


def euler_rhs(omega_body: np.ndarray, inertia: np.ndarray) -> np.ndarray:
    A, B, C = inertia
    p, q, r = omega_body
    dp = ((B - C) / A) * q * r
    dq = ((C - A) / B) * r * p
    dr = ((A - B) / C) * p * q
    return np.array([dp, dq, dr], dtype=float)


def rk2_step_omega(omega_body: np.ndarray, inertia: np.ndarray, dt: float) -> np.ndarray:
    k1 = euler_rhs(omega_body, inertia)
    omega_mid = omega_body + 0.5 * dt * k1
    k2 = euler_rhs(omega_mid, inertia)
    return omega_body + dt * k2


def quat_rhs(q: np.ndarray, omega_body: np.ndarray) -> np.ndarray:
    omega_quat = np.array([0.0, omega_body[0], omega_body[1], omega_body[2]], dtype=float)
    return 0.5 * quat_mul(q, omega_quat)


def rk2_step_quat(q: np.ndarray, omega_body: np.ndarray, dt: float) -> np.ndarray:
    k1 = quat_rhs(q, omega_body)
    q_mid = quat_normalize(q + 0.5 * dt * k1)
    k2 = quat_rhs(q_mid, omega_body)
    return quat_normalize(q + dt * k2)

def integrate_step_rk2(dumbbell: Dumbbell, omega_body: np.ndarray, q: np.ndarray, dt: float):
    omega_next = rk2_step_omega(omega_body, dumbbell.principal_inertia, dt)
    q_next = rk2_step_quat(q, omega_next, dt)
    return omega_next, q_next