"""Local integration-test registration. The deployment uses the owner's installed task."""
import json
from pathlib import Path
import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityCfg, EntityArticulationInfoCfg
from mjlab.tasks.registry import register_mjlab_task,load_rl_cfg
from supermimic.tasks.env_cfgs import gencoord_env_cfg
t=json.loads(Path("data/z01_official_comparison_v1/task.json").read_text())
def spec():
    s=mujoco.MjSpec.from_file(str(Path("assets/z01/robot.xml").resolve()))
    for item in list(s.actuators)+list(s.keys): s.delete(item)
    for n,v in t["actuators"].items():
        j=s.joint(n)
        j.damping=[v["damping"],0,0]
        j.frictionloss=v["frictionloss"]
    return s
def make():
    cfg=gencoord_env_cfg()
    acts=tuple(BuiltinPositionActuatorCfg(target_names_expr=(n,),stiffness=v['kp'],damping=v['kd'],effort_limit=v['effort'],armature=v['armature']) for n,v in t['actuators'].items())
    cfg.scene.entities={'robot':EntityCfg(init_state=EntityCfg.InitialStateCfg(pos=(0,0,.97),joint_pos=t['standing']),spec_fn=spec,articulation=EntityArticulationInfoCfg(actuators=acts,soft_joint_pos_limit_factor=.9))}
    cfg.scene.sensors=()
    cfg.viewer.body_name="base_link"
    cfg.commands['motion'].body_names=tuple(t['bodies'])
    cfg.commands['motion'].anchor_body_name='base_link'
    cfg.actions['joint_pos'].scale=t['scale']
    cfg.events['foot_friction'].params['asset_cfg'].geom_names=r'.*_collision'
    cfg.events['base_com'].params['asset_cfg'].body_names=('waist_pitch_link',)
    for g in cfg.observations.values():
        for term in g.terms.values():
            s=term.params.get('sensor_name')
            if s=='robot/imu_ang_vel':term.params['sensor_name']='robot/base_link_angular_velocity'
            if s=='robot/imu_lin_vel':term.params['sensor_name']='robot/base_link_velocity'
    return cfg
cfg=make()
register_mjlab_task('SuperMimic-GenCoord-Z01',cfg,cfg,load_rl_cfg('Mjlab-Tracking-Flat-Unitree-G1'))
