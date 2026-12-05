"""
===========================================================
  Mô phỏng Cánh Tay Robot 4 Bậc Tự Do (4-DOF Robot Arm)
  Sử dụng: Matplotlib 3D + Slider Widget
===========================================================

Kinematics:
  - Khớp 0 (Base)   : Xoay quanh trục Z  (θ₀)
  - Khớp 1 (Shoulder): Xoay quanh trục Y  (θ₁)
  - Khớp 2 (Elbow)  : Xoay quanh trục Y  (θ₂)
  - Khớp 3 (Wrist)  : Xoay quanh trục Y  (θ₃)

Ma trận chuyển đổi Denavit–Hartenberg (DH) rút gọn được dùng để
tính vị trí đầu ngón tay (end-effector) theo không gian 3D.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Slider, Button
from matplotlib.colors import to_rgba


# ─────────────────────────────────────────────────────────
#  Tham số cánh tay (độ dài các thanh nối, đơn vị: cm)
# ─────────────────────────────────────────────────────────
L0 = 10.0   # Chiều cao đế (Base height)
L1 = 20.0   # Thanh nối vai (Upper arm)
L2 = 16.0   # Thanh nối khuỷu (Forearm)
L3 = 10.0   # Thanh nối cổ tay (Wrist / End-effector)

LINK_LENGTHS = [L1, L2, L3]
JOINT_LIMITS = [
    (-180, 180),   # θ₀  Base  xoay toàn vòng
    (-90,  90),    # θ₁  Shoulder
    (-135, 135),   # θ₂  Elbow
    (-90,  90),    # θ₃  Wrist
]


# ─────────────────────────────────────────────────────────
#  Hàm Forward Kinematics
# ─────────────────────────────────────────────────────────

def rot_z(deg: float) -> np.ndarray:
    """Ma trận xoay quanh trục Z."""
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, -s, 0, 0],
                     [s,  c, 0, 0],
                     [0,  0, 1, 0],
                     [0,  0, 0, 1]])


def rot_y(deg: float) -> np.ndarray:
    """Ma trận xoay quanh trục Y."""
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[ c, 0, s, 0],
                     [ 0, 1, 0, 0],
                     [-s, 0, c, 0],
                     [ 0, 0, 0, 1]])


def trans(dx: float, dy: float, dz: float) -> np.ndarray:
    """Ma trận tịnh tiến."""
    return np.array([[1, 0, 0, dx],
                     [0, 1, 0, dy],
                     [0, 0, 1, dz],
                     [0, 0, 0,  1]])


def forward_kinematics(thetas: list[float]) -> list[np.ndarray]:
    """
    Tính vị trí (x, y, z) của tất cả các khớp.

    Trả về danh sách các điểm:
        [P_base, P_shoulder, P_elbow, P_wrist, P_end_effector]
    """
    t0, t1, t2, t3 = thetas

    # Điểm gốc
    P0 = np.array([0.0, 0.0, 0.0, 1.0])

    # --- Khớp 0: Base xoay quanh Z ---
    T_base = trans(0, 0, L0) @ rot_z(t0)

    # --- Khớp 1: Shoulder xoay quanh Y ---
    T_sh = T_base @ rot_y(t1)

    # --- Khớp 2: Elbow (sau khi tịnh tiến theo upper arm) ---
    T_el = T_sh @ trans(L1, 0, 0) @ rot_y(t2)

    # --- Khớp 3: Wrist (sau khi tịnh tiến theo forearm) ---
    T_wr = T_el @ trans(L2, 0, 0) @ rot_y(t3)

    # --- End-effector ---
    T_ee = T_wr @ trans(L3, 0, 0)

    # Trích xuất tọa độ (x, y, z)
    def pos(T: np.ndarray) -> np.ndarray:
        p = T @ P0
        return p[:3]

    points = [
        np.array([0.0, 0.0, 0.0]),    # Đế (ground)
        (T_base @ P0)[:3],             # Base top
        (T_sh   @ P0)[:3],             # Shoulder
        (T_el   @ P0)[:3],             # Elbow
        (T_wr   @ P0)[:3],             # Wrist
        (T_ee   @ P0)[:3],             # End-effector
    ]
    return points


# ─────────────────────────────────────────────────────────
#  Hàm vẽ cánh tay robot
# ─────────────────────────────────────────────────────────

JOINT_COLORS  = ['#2c3e50', '#e74c3c', '#e67e22', '#f1c40f', '#27ae60']
LINK_COLORS   = ['#95a5a6', '#3498db', '#9b59b6', '#1abc9c']
JOINT_SIZES   = [120, 100, 80, 70, 60]      # ms² của scatter
JOINT_LABELS  = ['Đế (Base)', 'Vai (Shoulder)',
                  'Khuỷu (Elbow)', 'Cổ tay (Wrist)', 'Đầu kẹp']


def draw_robot(ax: Axes3D, points: list[np.ndarray], thetas: list[float]):
    """Vẽ lại cánh tay robot lên trục 3D đã cho."""
    ax.cla()

    # -- Lưới nền --
    ax.set_facecolor('#f0f4f8')
    limit = L0 + L1 + L2 + L3 + 5
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(0, limit * 1.1)
    ax.set_xlabel('X (cm)', fontsize=9, color='#555')
    ax.set_ylabel('Y (cm)', fontsize=9, color='#555')
    ax.set_zlabel('Z (cm)', fontsize=9, color='#555')
    ax.set_title('🤖 Mô phỏng Cánh Tay Robot 4-DOF', fontsize=13, fontweight='bold', pad=12)

    # -- Vẽ mặt phẳng sàn (Z=0) --
    xx, yy = np.meshgrid(np.linspace(-limit, limit, 2),
                          np.linspace(-limit, limit, 2))
    ax.plot_surface(xx, yy, np.zeros_like(xx),
                    alpha=0.08, color='gray', zorder=0)

    # -- Vẽ các thanh nối (links) --
    link_pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    link_widths = [5, 4, 3.5, 3, 2.5]
    for i, (a, b) in enumerate(link_pairs):
        xs = [points[a][0], points[b][0]]
        ys = [points[a][1], points[b][1]]
        zs = [points[a][2], points[b][2]]
        color = LINK_COLORS[min(i, len(LINK_COLORS) - 1)]
        ax.plot(xs, ys, zs,
                color=color, linewidth=link_widths[i],
                solid_capstyle='round', zorder=3)

    # -- Vẽ các khớp (joints) --
    joint_indices = [1, 2, 3, 4, 5]   # Bỏ điểm 0 (mặt đất)
    for idx, ji in enumerate(joint_indices):
        p = points[ji]
        color = JOINT_COLORS[min(idx, len(JOINT_COLORS) - 1)]
        size  = JOINT_SIZES[min(idx, len(JOINT_SIZES) - 1)]
        ax.scatter(*p, s=size, c=color, zorder=5,
                   edgecolors='white', linewidths=1.5, depthshade=True)

    # -- Vẽ đế robot --
    theta_base = np.linspace(0, 2 * np.pi, 32)
    r_base = 8
    bx = r_base * np.cos(theta_base)
    by = r_base * np.sin(theta_base)
    bz = np.zeros_like(bx)
    ax.plot(bx, by, bz, color='#2c3e50', linewidth=2.5, zorder=4)
    ax.plot_surface(
        np.outer(np.linspace(0, r_base, 2), np.cos(theta_base)),
        np.outer(np.linspace(0, r_base, 2), np.sin(theta_base)),
        np.zeros((2, 32)),
        alpha=0.3, color='#2c3e50', zorder=1
    )

    # -- Vẽ trục tọa độ tại end-effector --
    ee = points[-1]
    ax.scatter(*ee, s=140, c='#e74c3c', marker='*',
               zorder=6, edgecolors='white', linewidths=1)

    # -- Hiển thị tọa độ end-effector --
    ee_text = f"EE: ({ee[0]:.1f}, {ee[1]:.1f}, {ee[2]:.1f}) cm"
    ax.text2D(0.02, 0.97, ee_text, transform=ax.transAxes,
              fontsize=9, color='#c0392b', fontweight='bold',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

    # -- Hiển thị góc các khớp --
    angle_text = (f"θ₀={thetas[0]:.0f}°  "
                  f"θ₁={thetas[1]:.0f}°  "
                  f"θ₂={thetas[2]:.0f}°  "
                  f"θ₃={thetas[3]:.0f}°")
    ax.text2D(0.02, 0.92, angle_text, transform=ax.transAxes,
              fontsize=9, color='#2c3e50',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

    # -- Góc nhìn mặc định --
    ax.view_init(elev=20, azim=45)
    ax.grid(True, alpha=0.3)


# ─────────────────────────────────────────────────────────
#  Giao diện chính
# ─────────────────────────────────────────────────────────

def build_gui():
    fig = plt.figure(figsize=(14, 8), facecolor='#ecf0f1')
    fig.canvas.manager.set_window_title('Robot Arm 4-DOF Simulator')

    # --- Trục 3D ---
    ax = fig.add_axes([0.0, 0.18, 0.72, 0.80], projection='3d')
    ax.set_box_aspect([1, 1, 1])

    # --- Panel thông tin bên phải ---
    ax_info = fig.add_axes([0.73, 0.55, 0.26, 0.42])
    ax_info.axis('off')
    info_text = (
        "CÁNH TAY ROBOT 4-DOF\n"
        "════════════════════\n\n"
        f"📏 Chiều dài thanh nối:\n"
        f"  • Base height : {L0:>5.1f} cm\n"
        f"  • Upper arm   : {L1:>5.1f} cm\n"
        f"  • Forearm     : {L2:>5.1f} cm\n"
        f"  • Wrist       : {L3:>5.1f} cm\n\n"
        "🔄 Giới hạn góc:\n"
        "  • θ₀ Base    : ±180°\n"
        "  • θ₁ Shoulder: ±90°\n"
        "  • θ₂ Elbow   : ±135°\n"
        "  • θ₃ Wrist   : ±90°\n\n"
        "📐 Kinematics: D-H\n"
        "  Xoay Base → Z\n"
        "  Shoulder → Y\n"
        "  Elbow    → Y\n"
        "  Wrist    → Y\n\n"
        "💡 Dùng slider bên dưới\n"
        "   để điều chỉnh góc khớp"
    )
    ax_info.text(0.05, 0.95, info_text, transform=ax_info.transAxes,
                 fontsize=8.5, verticalalignment='top',
                 fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='#dfe6e9', alpha=0.9))

    # --- Sliders ---
    slider_specs = [
        ("θ₀  Base",     JOINT_LIMITS[0], 0,   '#e74c3c'),
        ("θ₁  Shoulder", JOINT_LIMITS[1], 30,  '#e67e22'),
        ("θ₂  Elbow",    JOINT_LIMITS[2], -60, '#f39c12'),
        ("θ₃  Wrist",    JOINT_LIMITS[3], 20,  '#27ae60'),
    ]

    sliders = []
    slider_axes = []
    for i, (label, (vmin, vmax), init, color) in enumerate(slider_specs):
        ax_sl = fig.add_axes([0.08, 0.13 - i * 0.033, 0.60, 0.022])
        sl = Slider(ax_sl, label, vmin, vmax, valinit=init,
                    color=color, track_color='#bdc3c7')
        sl.label.set_fontsize(9)
        sl.valtext.set_fontsize(9)
        sliders.append(sl)
        slider_axes.append(ax_sl)

    # --- Nút Reset ---
    ax_reset = fig.add_axes([0.73, 0.48, 0.12, 0.05])
    btn_reset = Button(ax_reset, '↺ Reset', color='#3498db', hovercolor='#2980b9')
    btn_reset.label.set_color('white')
    btn_reset.label.set_fontweight('bold')

    # --- Nút Home (thẳng đứng) ---
    ax_home = fig.add_axes([0.87, 0.48, 0.12, 0.05])
    btn_home = Button(ax_home, '⬆ Home', color='#27ae60', hovercolor='#229954')
    btn_home.label.set_color('white')
    btn_home.label.set_fontweight('bold')

    # --- State ---
    init_thetas = [spec[2] for spec in slider_specs]
    state = {'thetas': init_thetas[:]}

    def update(_=None):
        thetas = [sl.val for sl in sliders]
        state['thetas'] = thetas
        pts = forward_kinematics(thetas)
        draw_robot(ax, pts, thetas)
        fig.canvas.draw_idle()

    def reset(_):
        for sl, spec in zip(sliders, slider_specs):
            sl.set_val(spec[2])

    def go_home(_):
        for sl in sliders:
            sl.set_val(0)

    for sl in sliders:
        sl.on_changed(update)

    btn_reset.on_clicked(reset)
    btn_home.on_clicked(go_home)

    # -- Vẽ lần đầu --
    pts = forward_kinematics(init_thetas)
    draw_robot(ax, pts, init_thetas)

    # -- Legend --
    legend_handles = [
        mpatches.Patch(color=LINK_COLORS[0], label='Cột đế'),
        mpatches.Patch(color=LINK_COLORS[1], label='Upper Arm'),
        mpatches.Patch(color=LINK_COLORS[2], label='Forearm'),
        mpatches.Patch(color=LINK_COLORS[3], label='Wrist'),
    ]
    ax.legend(handles=legend_handles, loc='upper right',
              fontsize=7.5, framealpha=0.7, ncol=2)

    plt.show()


if __name__ == '__main__':
    build_gui()
