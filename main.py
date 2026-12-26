import os
import numpy as np
from physics import simulate_trajectory, scan_sweet_spot
from visualizer import (
    plot_trajectory_comparison,
    plot_floater_scatter,
    plot_sweet_spot_heatmap,
)


def main():
    os.makedirs("images", exist_ok=True)

    # ===== 1. 三軌跡 3D 對比模擬 (強力上旋跳發) =====
    pos0 = [0.0, 0.0, 2.8]   # 擊球位置：底線中央、離地 2.8 m
    speed0 = 24.0            # 初速 24 m/s (~86.4 km/h)
    elev_deg = 10.5          # 仰角 10.5 度
    azim_deg = 0.0           # 水平正前方
    spin_rpm = 600.0         # 上旋 600 RPM

    res_vacuum = simulate_trajectory(pos0, speed0, elev_deg, azim_deg, spin_rpm=0, use_drag=False, use_magnus=False)
    res_drag = simulate_trajectory(pos0, speed0, elev_deg, azim_deg, spin_rpm=0, use_drag=True, use_magnus=False)
    res_spin = simulate_trajectory(pos0, speed0, elev_deg, azim_deg, spin_rpm=spin_rpm, spin_axis="topspin", use_drag=True, use_magnus=True)

    print("=== [1] 3D Trajectory Comparison ===")
    for name, r in [("Vacuum", res_vacuum), ("Drag Only", res_drag), ("Drag + Topspin", res_spin)]:
        clr = f"{r['net_clearance']:.2f} m" if r["net_clearance"] is not None else "N/A"
        print(f"  {name:15s} | Status: {r['status']:3s} | Net Clearance: {clr:7s} | Landing Y: {r['landing'][1]:.2f} m | Time: {r['flight_time']:.2f} s")

    plot_trajectory_comparison(res_vacuum, res_drag, res_spin)
    print("  -> Saved images/3d_trajectory.png\n")

    # ===== 2. 無旋飄球 (Floater) 蒙地卡羅模擬 =====
    print("=== [2] Floater Serve Simulation (30 trials) ===")
    rng = np.random.default_rng(42)
    floater_results = [
        simulate_trajectory(
            pos0=[0.0, 0.0, 2.5],
            speed0=19.5,
            elev_deg=11.0,
            azim_deg=0.0,
            spin_rpm=0.0,
            use_drag=True,
            use_magnus=False,
            floater_mode=True,
            rng=rng,
        )
        for _ in range(30)
    ]
    in_count = sum(1 for r in floater_results if r["status"] == "IN")
    print(f"  Result: {in_count}/30 landed IN")
    plot_floater_scatter(floater_results)
    print("  -> Saved images/floater_scatter.png\n")

    # ===== 3. 最佳發球角度視窗 (Sweet Spot) 熱力圖 =====
    print("=== [3] Scanning Serve Sweet Spot Heatmap ===")
    elevs, azims, grid = scan_sweet_spot(
        pos0=pos0,
        speed0=speed0,
        spin_rpm=spin_rpm,
        spin_axis="topspin",
        elev_range=(2, 22),
        azim_range=(-20, 20),
        n_grid=45,
    )
    success_rate = 100.0 * np.mean(grid)
    print(f"  Scanned {grid.size} angle combinations | Safe IN ratio: {success_rate:.1f}%")
    plot_sweet_spot_heatmap(elevs, azims, grid, speed0, spin_rpm)
    print("  -> Saved images/sweet_spot_heatmap.png\n")
    print("All simulations completed!")


if __name__ == "__main__":
    main()
