import json,os,resource,subprocess
import torch
print(json.dumps(dict(pid=os.getpid(),affinity=len(os.sched_getaffinity(0)),maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cuda=torch.cuda.get_device_name(),cuda_memory=torch.cuda.memory_allocated(),visible=os.getenv('CUDA_VISIBLE_DEVICES'))),flush=True)
print(subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv'],text=True),flush=True)
