import gymnasium as gym
import mujoco
import numpy as np

H = 0.2  # hill height in meters

def height(x, y):
    d = np.hypot(x - 1.5, y - 1.5)
    return H * np.clip((1.2- d) / 0.9, 0 , 1)


class ArenaEnv(gym.Env):
    def __init__(self):

    # OPEN MUJOCO XML IN EDITABLE FORM
        spec = mujoco.MjSpec.from_file("models/robot.xml")

    #move old flat floor out of the way
        for g in spec.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
                g.pos = [0, 0, -0.2]

    #ADD THE EMPTY HEIGHT FIELD
        n = 301
        spec.add_hfield(name= "arena" , size=[3,3,H,0.05], nrow=n, ncol=n,
                         userdata=np.zeros(n*n))
        spec.worldbody.add_geom(type= mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="arena")

    #BUILD THE MODEL
        self.model = spec.compile()
        x, y = np.meshgrid(np.linspace(-3, 3, n), np.linspace(-3, 3, n))
        self.model.hfield_data[:] = (height(x, y) / H).ravel()
        self.data = mujoco.MjData(self.model)
        self.chassis = self.model.body("chassis").id

    # WHAT IT SEES AND DOES
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape = (10,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1,1, shape=(2,), dtype=np.float32)
        
        
        self.cmd = np.zeros(2)        #WANTED[SPEED, TURN RATE]
        self.last = np.zeros(2)       #PREVIOUS ACTION
    
    
    def _rot(self):                      # chassis orientation as a 3x3 matrix
        return self.data.xmat[self.chassis].reshape(3, 3)

    def tilt(self):                      # lean from true vertical
        return float(np.arcsin(np.clip(-self._rot()[2, 0], -1, 1)))

    def speed(self):                     # speed in the direction it faces
        return float(np.dot(self.data.qvel[:3], self._rot()[:, 0]))

    def get_obs(self):
        return np.array([self.tilt(), self.data.qvel[4],
                         self.speed(), self.data.qvel[5],
                         self.data.qvel[6] / 10, self.data.qvel[7] / 10,
                         *self.cmd, *self.last], dtype=np.float32)

    def new_command(self):               # what we ask it to do
        self.cmd = self.np_random.uniform([-0.3, -1.5], [0.3, 1.5])
        if self.np_random.random() < 0.4:
            self.cmd[1] = 0              # often ask it to go straight

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # random place, direction and small lean
        x, y = self.np_random.uniform(-2, 2, 2)
        yaw = self.np_random.uniform(-np.pi, np.pi)
        pitch = self.np_random.uniform(-0.08, 0.08)

        # ground height under each wheel, so neither starts buried
        side = 0.075 * np.array([-np.sin(yaw), np.cos(yaw)])
        ground = max(height(x + side[0], y + side[1]), height(x - side[0], y - side[1]))

        # turn (yaw) and lean (pitch) combined as a quaternion
        cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
        cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
        self.data.qpos[:7] = [x, y, ground + 0.153, cy * cp, -sy * sp, cy * sp, sy * cp]
        mujoco.mj_forward(self.model, self.data)

        self.steps = 0
        self.last = np.zeros(2)
        self.new_command()
        return self.get_obs(), {}

    def step(self, action):
        action = np.clip(action, -1, 1)
        self.last = action.copy()

        # one action lasts 5 physics steps (10 ms)
        for _ in range(5):
            for i in range(2):                      # motor fades at high speed
                limit = 0.1 * max(0.0, 1 - abs(self.data.qvel[6 + i]) / 30)
                self.data.ctrl[i] = np.clip(0.1 * action[i], -limit, limit)
            mujoco.mj_step(self.model, self.data)
        self.steps += 1

        # score it
        tilt, v, w = self.tilt(), self.speed(), self.data.qvel[5]
        reward = float(0.5                                            # staying up
                       + np.exp(-((v - self.cmd[0]) / 0.15) ** 2)     # right speed
                       + np.exp(-((w - self.cmd[1]) / 0.4) ** 2)      # right turn
                       - tilt ** 2                                    # leaning
                       - 0.01 * np.sum(action ** 2))                  # effort

        fell = bool(abs(tilt) > np.radians(45) or self._rot()[2, 2] < 0.7)
        if self.steps % 300 == 0:                   # new command every 3 s
            self.new_command()

        return self.get_obs(), reward, fell, self.steps >= 1000, {}