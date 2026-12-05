import numpy as np
from scipy.ndimage import convolve1d

def compute_kinematic_baselines(x: np.ndarray, y: np.ndarray, dt: float = 0.1) -> dict:
    """
    Вычисляет классические кинематические метрики и линейные спектральные бейзлайны
    по сырым координатам трекинга (x, y) с шагом dt = 0.1 сек (10 Гц NFL tracking).
    """
    vx = np.gradient(x, dt)
    vy = np.gradient(y, dt)
    speed = np.hypot(vx, vy)

    ax = np.gradient(vx, dt)
    ay = np.gradient(vy, dt)
    accel = np.hypot(ax, ay)

    # 1. Kinematic Jerk (третья производная пути)
    jx = np.gradient(ax, dt)
    jy = np.gradient(ay, dt)
    jerk = np.hypot(jx, jy)

    # 2. Угловая скорость разворота вектора скорости
    heading = np.unwrap(np.arctan2(vy, vx))
    angular_vel = np.abs(np.gradient(heading, dt))

    # 3. Непрерывное вейвлет-преобразование (CWT на базе вейвлета Рикера)
    widths = np.arange(1, min(12, max(2, len(speed) // 2)))
    if len(speed) >= 6:
        cwt_energy = []
        for w in widths:
            t_vec = np.arange(-3 * w, 3 * w + 1, dtype=np.float64)
            wavelet = (1.0 - (t_vec / w) ** 2) * np.exp(-0.5 * (t_vec / w) ** 2)
            wavelet /= np.sqrt(w)
            conv_vx = convolve1d(vx, wavelet, mode="nearest")
            conv_vy = convolve1d(vy, wavelet, mode="nearest")
            cwt_energy.append(np.hypot(conv_vx, conv_vy))
        cwt_peak = float(np.max(np.mean(np.vstack(cwt_energy), axis=0)))
    else:
        cwt_peak = 0.0

    return {
        "max_speed": float(np.max(speed)),
        "max_accel": float(np.max(accel)),
        "max_jerk": float(np.max(jerk)),
        "mean_top3_jerk": float(np.mean(np.sort(jerk)[-3:])) if len(jerk) >= 3 else float(np.mean(jerk)),
        "max_angular_vel": float(np.max(angular_vel)),
        "cwt_burst_energy": cwt_peak,
    }
