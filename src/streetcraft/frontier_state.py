"""Full frontier replay signature, including all numeric model arrays and options."""
from collections import deque
from dataclasses import fields,is_dataclass
import hashlib,json
import gymnasium as gym
import mujoco,numpy as np

def integration(env):
    kind=mujoco.mjtState.mjSTATE_INTEGRATION
    out=np.empty(mujoco.mj_stateSize(env.model,kind),np.float64);mujoco.mj_getState(env.model,env.data,out,kind);return out

def signature(env,metric,obs):
    seen={}
    def freeze(value,path):
        if value is None or isinstance(value,(str,bool,int,float)):return value
        if isinstance(value,np.generic):return value.item()
        if isinstance(value,np.ndarray):return dict(dtype=str(value.dtype),shape=list(value.shape),sha256=hashlib.sha256(value.tobytes()).hexdigest())
        if isinstance(value,(mujoco.MjModel,mujoco.MjData)):return type(value).__name__
        if isinstance(value,np.random.Generator):return dict(generator=freeze(value.bit_generator.state,path+'.rng'))
        if isinstance(value,np.dtype):return str(value)
        if isinstance(value,gym.spaces.Box):return dict(box_low=freeze(value.low,path+'.low'),box_high=freeze(value.high,path+'.high'),dtype=str(value.dtype))
        if callable(value):return dict(callable_module=getattr(value,'__module__',''),callable_name=getattr(value,'__qualname__',type(value).__qualname__))
        if id(value)in seen:return dict(reference=seen[id(value)][0])
        seen[id(value)]=(path,value)
        if isinstance(value,dict):return [[freeze(k,path+'.item'+str(i)+'.key'),freeze(v,path+'.item'+str(i)+'.value')]for i,(k,v)in enumerate(sorted(value.items(),key=lambda item:repr(item[0])))]
        if isinstance(value,(list,tuple,deque)):
            return dict(type=type(value).__qualname__,values=[freeze(v,path+'.'+str(i))for i,v in enumerate(value)],maxlen=value.maxlen if isinstance(value,deque)else None)
        if isinstance(value,set):return dict(set=[freeze(v,path+'.set'+str(i))for i,v in enumerate(sorted(value,key=repr))])
        if is_dataclass(value):return dict(dataclass=type(value).__qualname__,fields={f.name:freeze(getattr(value,f.name),path+'.'+f.name)for f in fields(value)})
        if hasattr(value,'__dict__'):return dict(type=type(value).__qualname__,attributes=freeze(vars(value),path+'.attributes'))
        raise TypeError('Unrecorded frontier state type '+path+': '+str(type(value)))
    # HARD LIMIT: why: compare complete integration plus every numeric model array/option and all env/controller/observation/metric histories; drop when: a stronger versioned state-proof contract replaces this one.
    model={}
    for key in sorted(name for name in dir(env.model)if not name.startswith('_')):
        value=getattr(env.model,key)
        if isinstance(value,np.ndarray):
            if value.dtype.hasobject:raise TypeError('Opaque model object array '+key)
            model[key]=freeze(value,'model.'+key)
    options={}
    for key in sorted(name for name in dir(env.model.opt)if not name.startswith('_')):
        value=getattr(env.model.opt,key)
        if callable(value):continue
        options[key]=freeze(value,'options.'+key)
    model['options']=options
    model['names_sha256']=hashlib.sha256(env.model.names).hexdigest()
    state=dict(integration=freeze(integration(env),'integration'),model=model,environment=freeze(vars(env),'environment'),metric=freeze(vars(metric),'metric'),observation=freeze(obs,'observation'))
    return state,hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()
