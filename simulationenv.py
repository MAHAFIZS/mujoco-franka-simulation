import socket
import struct
import time
from threading import Thread

import glfw
import mujoco
import numpy as np


class Demo:
    # neutral arm configuration (rad)
    qpos0 = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
    # 6D impedance gains (pos xyz, ori rpy in body frame)
    Kp = np.array([600.0, 600.0, 600.0, 30.0, 30.0, 30.0])
    Kd = 2.0 * np.sqrt(Kp)

    height, width = 480, 640
    fps = 60

    def __init__(self):
        # ---- load model & init state
        self.model = mujoco.MjModel.from_xml_path("world.xml")
        self.data = mujoco.MjData(self.model)

        # set initial arm pose
        for i in range(1, 8):
            self.data.joint(f"panda_joint{i}").qpos = self.qpos0[i - 1]
        mujoco.mj_forward(self.model, self.data)

        # report initial hand orientation (wxyz)
        init_q = self.data.body("panda_hand").xquat.copy()
        print("Initial hand quaternion (w,x,y,z):", init_q)

        # desired pose starts at current pose
        self.xpos_d = self.data.body("panda_hand").xpos.copy()
        self.xquat_d = self.data.body("panda_hand").xquat.copy()

        # optional Cartesian offset so (0,0,0) from sender maps nicely in sim
        self.pos_offset = np.array([0.5, 0.0, 0.3])

        # (optional) one-time neutral alignment:
        # self.q_map_left = self.data.body("panda_hand").xquat.copy()
        self.q_map_left = None

        # camera & scene
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.cam)

        # free camera looking at the hand
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = self.data.body("panda_hand").xpos
        self.cam.distance = 0.8
        self.cam.elevation = -20
        self.cam.azimuth = 130

        self.scene = mujoco.MjvScene(self.model, maxgeom=10000)

        # mouse state for rotation
        self._mouse_left = False
        self._last_x = 0.0
        self._last_y = 0.0

        # UDP
        self.setup_udp()

        # print throttle
        self._last_print = 0.0
        self._print_dt = 0.10  # seconds between prints

        # run flag
        self.run = True

    # ---------- UDP I/O ----------
    def setup_udp(self):
        self.UDP_IP = "127.0.0.1"
        self.UDP_PORT = 5005
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.UDP_IP, self.UDP_PORT))
        self.sock.setblocking(False)
        print(f"[INFO] UDP listener on {self.UDP_IP}:{self.UDP_PORT} (7 doubles)")

    def get_udp_pose(self):
        # Non-blocking receive of [x,y,z,qx,qy,qz,qw] (7 float64 LE) and apply as ABS pose.
        try:
            msg, _ = self.sock.recvfrom(8 * 7)  # 56 bytes
        except BlockingIOError:
            return

        if len(msg) < 56:
            return

        # Unpack little-endian doubles from C#
        x, y, z, qx, qy, qz, qw = struct.unpack("<7d", msg[:56])

        # Absolute position (optionally offset so it's in front of the robot)
        self.xpos_d = np.array([x, y, z], dtype=float) + self.pos_offset

        # Incoming is [qx,qy,qz,qw] -> MuJoCo wants [w,x,y,z]; normalize
        q_wxyz = np.array([qw, qx, qy, qz], dtype=float)
        q_wxyz /= (np.linalg.norm(q_wxyz) + 1e-12)

        # Optional: one-time neutral alignment (pre-multiply) if defined in __init__
        if self.q_map_left is not None:
            out = np.zeros(4, dtype=float)
            mujoco.mju_mulQuat(out, self.q_map_left, q_wxyz)
            self.xquat_d = out / (np.linalg.norm(out) + 1e-12)
        else:
            self.xquat_d = q_wxyz

        # Throttled debug print
        now = time.time()
        if now - self._last_print > self._print_dt:
            self._last_print = now
            print(
                f"[UDP] recv xyz=({x:.3f},{y:.3f},{z:.3f}) "
                f"q_recv(qx,qy,qz,qw)=({qx:.4f},{qy:.4f},{qz:.4f},{qw:.4f}) "
                f"→ apply pos=({self.xpos_d[0]:.3f},{self.xpos_d[1]:.3f},{self.xpos_d[2]:.3f}) "
                f"quat_wxyz=({self.xquat_d[0]:.4f},{self.xquat_d[1]:.4f},{self.xquat_d[2]:.4f},{self.xquat_d[3]:.4f})"
            )

    # ---------- simple helpers ----------
    def gripper(self, open=True):
        # only if you have these actuators defined in world.xml
        try:
            self.data.actuator("pos_panda_finger_joint1").ctrl = 0.04 if open else 0.0
            self.data.actuator("pos_panda_finger_joint2").ctrl = 0.04 if open else 0.0
        except KeyError:
            pass

    # ---------- controller ----------
    def control(self, xpos_d, xquat_d):
        # current pose
        xpos = self.data.body("panda_hand").xpos
        xquat = self.data.body("panda_hand").xquat

        # 6xN Jacobian (position + orientation wrt base)
        nv = self.model.nv
        jacp = np.zeros((3, nv))
        jacr = np.zeros((3, nv))
        bodyid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "panda_hand")
        mujoco.mj_jacBody(self.model, self.data, jacp, jacr, bodyid)
        J = np.vstack((jacp, jacr))

        # 6D error (orientation error in hand frame)
        error = np.zeros(6)
        error[:3] = xpos_d - xpos
        dq_quat = np.zeros(3)
        mujoco.mju_subQuat(dq_quat, xquat, xquat_d)        # "difference" quaternion → vector part
        mujoco.mju_rotVecQuat(dq_quat, dq_quat, xquat)     # express in current hand frame
        error[3:] = -dq_quat

        # end-effector spatial velocity
        v6 = J @ self.data.qvel

        # task-space PD wrench
        wrench = self.Kp * error - self.Kd * v6

        # map to joint torques and add bias (gravity, Coriolis, etc.)
        tau = J.T @ wrench + self.data.qfrc_bias

        # write torques to the 7 arm actuators
        for i in range(1, 8):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"panda_joint{i}")
            idx = int(self.model.jnt_dofadr[jid])
            val = float(np.atleast_1d(tau[idx]).item())
            self.data.actuator(f"panda_joint{i}").ctrl = val

        # optional debug of current pose (rate-limited)
        now = time.time()
        if now - self._last_print > self._print_dt:
            self._last_print = now
            print(
                f"[CTRL] cur xyz=({xpos[0]:.3f},{xpos[1]:.3f},{xpos[2]:.3f}) "
                f"cur quat_wxyz=({xquat[0]:.4f},{xquat[1]:.4f},{xquat[2]:.4f},{xquat[3]:.4f})"
            )

    # ---------- mouse & camera callbacks ----------
    def _scroll_callback(self, window, xoffset, yoffset):
        """Mouse-wheel zoom: yoffset>0 zoom in, yoffset<0 zoom out."""
        if yoffset == 0:
            return
        zoom_factor = 0.9 if yoffset > 0 else 1.1
        self.cam.distance *= zoom_factor
        self.cam.distance = float(np.clip(self.cam.distance, 0.1, 3.0))

    def _mouse_button_callback(self, window, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            if action == glfw.PRESS:
                self._mouse_left = True
                self._last_x, self._last_y = glfw.get_cursor_pos(window)
            elif action == glfw.RELEASE:
                self._mouse_left = False

    def _cursor_pos_callback(self, window, xpos, ypos):
        if not self._mouse_left:
            self._last_x, self._last_y = xpos, ypos
            return

        dx = xpos - self._last_x
        dy = ypos - self._last_y
        self._last_x, self._last_y = xpos, ypos

        scale = 0.01
        # horizontal and vertical rotation
        mujoco.mjv_moveCamera(
            self.model,
            mujoco.mjtMouse.mjMOUSE_ROTATE_H,
            scale * dx,
            0.0,
            self.scene,
            self.cam,
        )
        mujoco.mjv_moveCamera(
            self.model,
            mujoco.mjtMouse.mjMOUSE_ROTATE_V,
            0.0,
            scale * dy,
            self.scene,
            self.cam,
        )

    # ---------- sim loops ----------
    def step(self):
        while self.run:
            self.get_udp_pose()
            self.control(self.xpos_d, self.xquat_d)
            mujoco.mj_step(self.model, self.data)
            time.sleep(1e-3)

    def render(self):
        if not glfw.init():
            raise RuntimeError("Could not initialize GLFW")

        glfw.window_hint(glfw.SAMPLES, 8)
        window = glfw.create_window(self.width, self.height, "Demo", None, None)
        if not window:
            glfw.terminate()
            raise RuntimeError("Could not create GLFW window")

        glfw.make_context_current(window)

        # register callbacks
        glfw.set_scroll_callback(window, self._scroll_callback)
        glfw.set_mouse_button_callback(window, self._mouse_button_callback)
        glfw.set_cursor_pos_callback(window, self._cursor_pos_callback)

        self.context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        opt = mujoco.MjvOption()
        pert = mujoco.MjvPerturb()
        viewport = mujoco.MjrRect(0, 0, self.width, self.height)

        while not glfw.window_should_close(window):
            w, h = glfw.get_framebuffer_size(window)
            viewport.width, viewport.height = w, h

            mujoco.mjv_updateScene(
                self.model, self.data, opt, pert, self.cam,
                mujoco.mjtCatBit.mjCAT_ALL, self.scene
            )
            mujoco.mjr_render(viewport, self.scene, self.context)

            glfw.swap_buffers(window)
            glfw.poll_events()
            time.sleep(1.0 / self.fps)

        self.run = False
        glfw.terminate()

    def start(self):
        t = Thread(target=self.step, daemon=True)
        t.start()
        self.render()


if __name__ == "__main__":
    Demo().start()
