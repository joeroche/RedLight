"""Observation-only target decoding; output remains normalized raw Gym actions."""
import hashlib,json,math
import numpy as np
from streetcraft.v2_contract import OBS_DIM,OBS_FRAME_DIM,OBS_SCHEMA_HASH
# ASSUMPTION: why:centre targets on the right lane and cover both road/shoulder directions; this is an explicit controller prior, not equivalent unrestricted actuator authority; drop when: physical recovery/triage comparisons support another target range.
LATERAL_SCALE=7.2
# HARD LIMIT: why:frozen ego drive governor25m/s; drop when: vehicle calibration changes.
SPEED_SCALE=25.

def encode_targets(lateral,speed):
 if not -9.<=lateral<=5.4 or not 0.<=speed<=SPEED_SCALE:raise ValueError('Teacher target outside declared contract')
 # ASSUMPTION: why:an interior stop label makes BC stop prediction robust; negative target actions are redundant stops, so entropy must be zero for the raw-output target actor; drop when: matched stop/move evidence supports another encoding.
 return np.array([(lateral+1.8)/LATERAL_SCALE,speed/SPEED_SCALE if speed>0 else -.5],np.float32)

def decode_values(obs,lateral,speed,contract='main'):
 if contract not in ('arena','main'):raise ValueError('Unknown decoder contract')
 x=np.asarray(obs)[-OBS_FRAME_DIM:];cs,sn=map(float,x[5:7]);vx=25.*(cs*x[0]-sn*x[1]);vy=25.*(sn*x[0]+cs*x[1]);yaw=math.atan2(sn,cs);omega=5.*float(x[2]);dy=float(x[7])*70.+lateral+1.8
 # HARD LIMIT: why:match the frozen physical witness track() feedback exactly on unsaturated observations; drop when: versioned witness/controller changes.
 desired_vy=float(np.clip(1.8*dy,-4.,4.));desired_yaw=float(np.clip(math.atan2(desired_vy,max(3.,vx)),-.55,.55));steer=float(np.clip((2.8*(desired_yaw-yaw)-.25*omega-.04*vy)/.45,-1.,1.));accel=float(np.clip(1.5*(speed-vx),-8.,3.))
 if contract=='main' and speed<=.05 and .15<vx<2.5:return np.array([steer,-1.],np.float32)
 return np.array([steer,accel/(8. if accel<0 else 3.)],np.float32)

def decode_actions(obs,targets,contract='main'):
 a=np.asarray(targets);return decode_values(obs,-1.8+LATERAL_SCALE*float(a[0]),SPEED_SCALE*max(0.,float(a[1])),contract)

def decode_torch(obs,targets,contract='main'):
 import torch
 x=obs[:,-OBS_FRAME_DIM:];cs,sn=x[:,5],x[:,6];vx=25*(cs*x[:,0]-sn*x[:,1]);vy=25*(sn*x[:,0]+cs*x[:,1]);yaw=torch.atan2(sn,cs);omega=5*x[:,2];dy=70*x[:,7]+LATERAL_SCALE*targets[:,0];speed=SPEED_SCALE*torch.clamp(targets[:,1],min=0.)
 desired_vy=torch.clamp(1.8*dy,-4.,4.);desired_yaw=torch.clamp(torch.atan2(desired_vy,torch.clamp(vx,min=3.)),-.55,.55);steer=torch.clamp((2.8*(desired_yaw-yaw)-.25*omega-.04*vy)/.45,-1.,1.);accel=torch.clamp(1.5*(speed-vx),-8.,3.);longitudinal=accel/torch.where(accel<0,8.,3.)
 if contract=='main':longitudinal=torch.where((speed<=.05)&(vx>.15)&(vx<2.5),-torch.ones_like(vx),longitudinal)
 elif contract!='arena':raise ValueError('Unknown decoder contract')
 return torch.stack((steer,longitudinal),dim=-1)

def contract_hash(contract='main'):
 from pathlib import Path
 payload=dict(observation_schema=OBS_SCHEMA_HASH,external_action='normalized raw steer/throttle',internal_targets=dict(lateral_scale=LATERAL_SCALE,speed_scale=SPEED_SCALE,stop_label=-.5),decoder=contract,decoder_source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),entropy_coefficient=0.)
 return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
