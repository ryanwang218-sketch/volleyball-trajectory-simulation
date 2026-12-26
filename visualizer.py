import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from physics import COURT_LENGTH, COURT_WIDTH, NET_Y, NET_HEIGHT


def _draw_court_3d(ax):
    """在 3D 座標軸上繪製標準尺寸排球場與球網"""
    # 地板邊界
    floor_x = [-COURT_WIDTH / 2, COURT_WIDTH / 2, COURT_WIDTH / 2, -COURT_WIDTH / 2, -COURT_WIDTH / 2]
    floor_y = [0, 0, COURT_LENGTH, COURT_LENGTH, 0]
    floor_z = [0, 0, 0, 0, 0]
    ax.plot(floor_x, floor_y, floor_z, color="black", linewidth=2)

    # 3m 攻擊線與中線
    for y_line in [6.0, NET_Y, 12.0]:
        ax.plot([-COURT_WIDTH / 2, COURT_WIDTH / 2], [y_line, y_line], [0, 0], color="gray", linestyle="--", linewidth=1)

    # 球網面 (半透明)
    net_verts = [
        [
            (-COURT_WIDTH / 2, NET_Y, NET_HEIGHT - 1.0),
            (COURT_WIDTH / 2, NET_Y, NET_HEIGHT - 1.0),
            (COURT_WIDTH / 2, NET_Y, NET_HEIGHT),
            (-COURT_WIDTH / 2, NET_Y, NET_HEIGHT),
        ]
    ]
    ax.add_collection3d(Poly3DCollection(net_verts, facecolors="skyblue", alpha=0.35, edgecolors="navy"))

    # 標柱
    for x_post in [-COURT_WIDTH / 2, COURT_WIDTH / 2]:
        ax.plot([x_post, x_post], [NET_Y, NET_Y], [0, NET_HEIGHT + 0.1], color="black", linewidth=2)

    ax.set_xlim(-6, 6)
    ax.set_ylim(-1, 22)
    ax.set_zlim(0, 6)
    ax.set_box_aspect([12, 23, 6])  # 保持真實空間比例
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")


def plot_trajectory_comparison(res_vacuum, res_drag, res_spin, save_path="images/3d_trajectory.png"):
    """繪製三種物理條件下的 3D 飛行軌跡對比圖"""
    fig = plt.figure(figsize=(10, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    _draw_court_3d(ax)

    for res, label, color, ls in [
        (res_vacuum, f"Vacuum (No Drag): {res_vacuum['status']}", "gray", "--"),
        (res_drag, f"Drag Only (No Spin): {res_drag['status']}", "orange", "-."),
        (res_spin, f"Drag + Topspin: {res_spin['status']}", "crimson", "-"),
    ]:
        traj = res["trajectory"]
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label=label, color=color, linestyle=ls, linewidth=2.2)
        ax.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], color=color, s=40)

    ax.set_title("3D Volleyball Serve Trajectory Comparison", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    ax.view_init(elev=18, azim=-55)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_floater_scatter(results, save_path="images/floater_scatter.png"):
    """繪製無旋飄球 (Floater) 多次模擬之落點分布圖"""
    fig, ax = plt.subplots(figsize=(7, 9))

    # 畫出對方半場邊界 (y: 9 ~ 18, x: -4.5 ~ 4.5)
    rect_x = [-COURT_WIDTH / 2, COURT_WIDTH / 2, COURT_WIDTH / 2, -COURT_WIDTH / 2, -COURT_WIDTH / 2]
    rect_y = [NET_Y, NET_Y, COURT_LENGTH, COURT_LENGTH, NET_Y]
    ax.plot(rect_x, rect_y, color="black", linewidth=2, label="Court Boundary")
    ax.axhline(12.0, color="gray", linestyle="--", linewidth=1, label="3m Attack Line")

    in_pts = [r["landing"] for r in results if r["status"] == "IN"]
    out_pts = [r["landing"] for r in results if r["status"] != "IN"]

    if in_pts:
        in_pts = np.array(in_pts)
        ax.scatter(in_pts[:, 0], in_pts[:, 1], color="seagreen", s=50, alpha=0.8, label=f"IN ({len(in_pts)})")
    if out_pts:
        out_pts = np.array(out_pts)
        ax.scatter(out_pts[:, 0], out_pts[:, 1], color="crimson", s=50, alpha=0.8, label=f"OUT/NET ({len(out_pts)})")

    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(8, 21)
    ax.set_aspect("equal")
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_title("Floater Serve Landing Dispersion (Monte Carlo Simulation)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_sweet_spot_heatmap(elevs, azims, grid, speed0, spin_rpm, save_path="images/sweet_spot_heatmap.png"):
    """繪製最佳發球角度視窗 (Sweet Spot) 熱力圖"""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(
        grid,
        origin="lower",
        extent=[azims[0], azims[-1], elevs[0], elevs[-1]],
        aspect="auto",
        cmap="RdYlGn",
        alpha=0.85,
    )
    ax.set_xlabel("Horizontal Angle (deg)")
    ax.set_ylabel("Elevation Angle (deg)")
    ax.set_title(
        f"Serve Sweet Spot (Speed={speed0:.1f} m/s, Topspin={spin_rpm:.0f} RPM)\nGreen = Safe IN, Red = NET / OUT",
        fontsize=12,
        fontweight="bold",
    )
    plt.colorbar(im, ax=ax, ticks=[0, 1], label="Result (0=Fail, 1=IN)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
