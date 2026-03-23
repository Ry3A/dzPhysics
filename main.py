import keyboard
from hammer import *

delta_t = 0.05

# Положение системы:
hammer = Hammer(0.7, 3, 1.0, 1)
# Состояние системы (положение + скорость):
v_c = np.array([0.1, 0.1, 1.0])
w = np.array([5.0, 5.0, 0.0])
# Внешние силы, меняющие скорости:
W_c = np.array([0.0, 0.0, -1.0])
M_c = np.array([-1.0, -1.0, 0.0])

draw_hammer(hammer)
while True:
    plt.waitforbuttonpress()
    if keyboard.is_pressed('space'):
        break

for i in range(100000):
    # Перемещение центра масс:
    v_c += W_c*delta_t
    hammer.r_c += v_c*delta_t

    # Вращение молотка вокруг центра масс:

    # Динамические уравнения Эйлера в локальной системе координат:
    p_i, q_i, r_i = rotate_r(inverse(hammer.Q), w)
    M_cx_i, M_cy_i, M_cz_i = rotate_r(inverse(hammer.Q), M_c)
    p_i_dot = (M_cx_i - (hammer.C-hammer.B)*q_i*r_i) / hammer.A
    q_i_dot = (M_cy_i - (hammer.A-hammer.C)*p_i*r_i) / hammer.B
    r_i_dot = (M_cz_i - (hammer.B-hammer.A)*p_i*q_i) / hammer.C
    p_i += p_i_dot * delta_t
    q_i += q_i_dot * delta_t
    r_i += r_i_dot * delta_t

    # Кинематические уравнения Эйлера в глобальной системе координат
    w = rotate_r(hammer.Q, [p_i, q_i, r_i])
    Q_i_dot = 0.5 * multiply(np.array([0, w[0], w[1], w[2]]), hammer.Q)
    hammer.Q += Q_i_dot * delta_t
    hammer.Q /= np.sqrt(norm(hammer.Q))

    draw_hammer(hammer)
    plt.pause(delta_t)
