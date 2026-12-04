import multiprocessing as mp,time,tempfile,unittest
from streetcraft.train_v2 import evaluation_lease

def lease_worker(path,barrier,active,peak):
 barrier.wait()
 with evaluation_lease(path,2):
  with active.get_lock():active.value+=1;peak.value=max(peak.value,active.value)
  time.sleep(.2)
  with active.get_lock():active.value-=1
class LeaseTests(unittest.TestCase):
 def test_two_eval_pools_never_admit_three_workers(self):
  ctx=mp.get_context('spawn');active=ctx.Value('i',0);peak=ctx.Value('i',0);barrier=ctx.Barrier(3)
  with tempfile.TemporaryDirectory() as d:
   ps=[ctx.Process(target=lease_worker,args=(d,barrier,active,peak)) for _ in range(3)]
   for p in ps:p.start()
   try:
    for p in ps:p.join(20);self.assertEqual(p.exitcode,0)
    self.assertEqual(peak.value,2);self.assertEqual(active.value,0)
   finally:
    for p in ps:
     if p.is_alive():p.terminate();p.join()
if __name__=='__main__':unittest.main()
