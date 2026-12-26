import numpy as np

# 國際標準排球與球場常數 (FIVB 標準)
G = 9.81                  # 重力加速度 (m/s^2)
RHO = 1.225               # 空氣密度 (kg/m^3, 15°C 海平面)
MASS = 0.27               # 排球質量 (kg)
RADIUS = 0.105            # 排球半徑 (m)
AREA = np.pi * RADIUS**2  # 球體截面積 (m^2)
MAGNUS_COEFF = 0.00045    # 馬格納斯力經驗常數 S (N*s^2/m)

COURT_LENGTH = 18.0       # 球場總長 y: 0 ~ 18 m (己方底線 y=0, 球網 y=9, 對方底線 y=18)
COURT_WIDTH = 9.0         # 球場寬度 x: -4.5 ~ 4.5 m
NET_Y = 9.0               # 球網位置 (m)
NET_HEIGHT = 2.43         # 男子網高 (m) 


def simulate_trajectory(pos0,#起點
    speed0,#初速
    elev_deg,#仰角
    azim_deg,#左右偏角
    spin_rpm=0.0,#轉速
    spin_axis="topspin",#旋轉方向(預設上旋)
    use_drag=True,#空氣阻力條件
    use_magnus=True,#Magnus Force條件
    floater_mode=False,#飄球模式
    dt=0.001,#時間間隔
    rng=None,
):
    """
    使用半隱式歐拉法 (Semi-implicit Euler Method) 模擬 3D 排球飛行軌跡。

    座標系定義：
      x: 左右方向 (-4.5 ~ 4.5 m)
      y: 前後方向 (0 m 為己方底線 9 m 為球網 18 m 為對方底線)
      z: 垂直高度 (0 m 為地面)
    """
    if rng is None:
        rng = np.random.default_rng()

    # 角度轉弧度
    elev = np.radians(elev_deg)
    azim = np.radians(azim_deg)

    # 初始位置與速度向量
    pos = np.array(pos0, dtype=float)
    vx = speed0 * np.cos(elev) * np.sin(azim)
    vy = speed0 * np.cos(elev) * np.cos(azim)
    vz = speed0 * np.sin(elev)
    vel = np.array([vx, vy, vz], dtype=float)

    # 將轉速 (RPM) 轉為角速度向量 omega (rad/s)
    omega_mag = spin_rpm * 2.0 * np.pi / 60.0
    if spin_axis == "topspin":
        # 球往 +y 飛，上旋代表球頂往前轉，依右手定則角速度朝 +x
        omega = np.array([omega_mag, 0.0, 0.0])
    elif spin_axis == "backspin":
        omega = np.array([-omega_mag, 0.0, 0.0])
    elif spin_axis == "sidespin_left":
        omega = np.array([0.0, 0.0, omega_mag])
    elif spin_axis == "sidespin_right":
        omega = np.array([0.0, 0.0, -omega_mag])
    else:
        omega = np.array([0.0, 0.0, 0.0])

    trajectory = [pos.copy()]
    hit_net = False
    net_clearance = None
    passed_net = False
    t = 0.0

    # 飄球隨機側向擾動相位與振幅
    phase_x = rng.uniform(0, 2 * np.pi)
    phase_z = rng.uniform(0, 2 * np.pi)

    while pos[2] > 0.0 and t < 5.0:
        speed = np.linalg.norm(vel)
        if speed == 0:
            break

        # 1. 重力
        F_g = np.array([0.0, 0.0, -MASS * G])

        # 2. 二次方空氣阻力
        if use_drag:
            # 近似雷諾數 (空氣運動黏滯係數約 1.5e-5 m^2/s)
            Re = speed * (2 * RADIUS) / 1.5e-5
            if floater_mode:
                # 無旋飄球在阻力危機區間 (Re ~ 1.5e5 - 3e5) Cd 會震盪
                Cd = 0.45 + 0.12 * np.sin(0.00005 * Re) + rng.normal(0, 0.03)
                Cd = np.clip(Cd, 0.2, 0.65)
            else:
                Cd = 0.47  # 一般球體標準阻力係數
            F_d = -0.5 * RHO * Cd * AREA * speed * vel
        else:
            F_d = np.zeros(3)

        # 3. 馬格納斯力 (F_M = S * omega x v)
        if use_magnus and omega_mag > 0:
            F_m = MAGNUS_COEFF * np.cross(omega, vel)
        else:
            F_m = np.zeros(3)

        # 4. 飄球微幅側向與上下紊流擾動
        if floater_mode:
            fluct_x = 0.35 * np.sin(10.0 * t + phase_x) + rng.normal(0, 0.15)
            fluct_z = 0.20 * np.cos(8.0 * t + phase_z) + rng.normal(0, 0.10)
            F_fluct = np.array([fluct_x, 0.0, fluct_z])
        else:
            F_fluct = np.zeros(3)

        # 牛頓第二定律 F = ma
        acc = (F_g + F_d + F_m + F_fluct) / MASS

        # 半隱式歐拉法更新：先更新速度，再用新速度更新位置
        prev_pos = pos.copy()
        vel = vel + acc * dt
        pos = pos + vel * dt
        t += dt

        trajectory.append(pos.copy())

        # 偵測是否過網或觸網 (從 y < 9 跨到 y >= 9)
        if not passed_net and prev_pos[1] < NET_Y <= pos[1]:
            ratio = (NET_Y - prev_pos[1]) / (pos[1] - prev_pos[1])
            z_at_net = prev_pos[2] + ratio * (pos[2] - prev_pos[2])
            net_clearance = z_at_net - NET_HEIGHT
            passed_net = True
            if z_at_net <= NET_HEIGHT:
                hit_net = True
                break

    traj_arr = np.array(trajectory)
    landing = traj_arr[-1]

    # 判定結果
    if hit_net:
        status = "NET"
    elif (
        NET_Y < landing[1] <= COURT_LENGTH
        and -COURT_WIDTH / 2 <= landing[0] <= COURT_WIDTH / 2
    ):
        status = "IN"
    else:
        status = "OUT"

    return {
        "trajectory": traj_arr,
        "landing": landing,
        "flight_time": t,
        "hit_net": hit_net,
        "net_clearance": net_clearance,
        "status": status,
        "final_speed": float(np.linalg.norm(vel)),
    }


def scan_sweet_spot(
    pos0, speed0, spin_rpm, spin_axis="topspin", elev_range=(0, 25), azim_range=(-18, 18), n_grid=45
):
    """
    網格參數掃描 (Grid Search)
    固定初速與轉速，掃描不同仰角與水平偏角，回傳是否成功過網且落在界內 (1=IN, 0=NET/OUT)。
    """
    elevs = np.linspace(elev_range[0], elev_range[1], n_grid)
    azims = np.linspace(azim_range[0], azim_range[1], n_grid)
    grid = np.zeros((len(elevs), len(azims)), dtype=int)

    for i, el in enumerate(elevs):
        for j, az in enumerate(azims):
            res = simulate_trajectory(
                pos0=pos0,
                speed0=speed0,
                elev_deg=el,
                azim_deg=az,
                spin_rpm=spin_rpm,
                spin_axis=spin_axis,
                use_drag=True,
                use_magnus=True,
                dt=0.005,  # 掃描時用稍大步長加速計算
            )
            grid[i, j] = 1 if res["status"] == "IN" else 0

    return elevs, azims, grid
