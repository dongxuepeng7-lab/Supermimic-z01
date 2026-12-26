import json,torch,time
from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib
from partymimic.robot import get_robot
from partymimic.experiments.parameters import parameterized_robot
torch.set_num_threads(3)
dev='cuda:0'
opts=json.load(open('configs/ral/z01_supermimic_comparison_v1.json'))["inputs"]
r=parameterized_robot(get_robot('z01'), opts["params"],"identified")
k=Kinematics(r,dev)
m=MotionLib.from_dir(opts['motion_dir'],r,k,dev)
m.set_interface("joint",r.tracked_bodies)
print(m.clip_len.min(),m.clip_len.max(),m.num_frames,r.tracked_bodies)
mdp=MDP(k,m,torch.tensor(r.default_joint_pos_list(), device=dev),XiLayout(r,dev).dim,r.sensing)
env=TrackingSim(make_sim(r), 163, r,m,mdp,dev,eval_mode=True,randomize=False)
print(env.pipe.stateful,env.robot.joint_names,env.robot.body_names)
print(env.sim.model.body_mass.shape,env.sim.model.body_inertia.shape,env.sim.data.qfrc_actuator.shape,env.sim.data.xfrc_applied.shape)
print(env.sim.mj_model.jnt_actfrcrange)
print(env.sim.mj_model.actuator_forcerange)
print(env.sim.mj_model.body_mass)
print(env.sim.mj_model.jnt_dofadr)
env.reset(torch.arange(163,device=dev),m.clip_start.clone())
a=torch.zeros((163,26),device=dev)
for i in range(3):
 env.step(a)
print(env.sim.data.qfrc_actuator[0])
torch.cuda.synchronize()
start=time.time()
for i in range(100):
 env.step(a)
torch.cuda.synchronize()
print('t100',time.time()-start)
