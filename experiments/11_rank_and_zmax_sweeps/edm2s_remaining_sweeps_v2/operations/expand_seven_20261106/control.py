"""Increase replacement-array capacity as original workers finish, never exceeding 4+3."""
import json,subprocess,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def main():
 state=json.loads((HERE/'placement.json').read_text())
 groups=state['plans'][0]['replacement']
 old=state['plans'][0]['running']
 previous={}
 while True:
  if (ROOT/'PAUSE').exists():return
  lines=subprocess.check_output(['squeue','-h','-r','-u','user','-o','%i|%T'],text=True).splitlines()
  live={line.split('|')[0] for line in lines if line.split('|')[1] in ['RUNNING','COMPLETING','CONFIGURING']}
  remaining=False
  for hardware,limit in [('a40',4),('blackwell',3)]:
   count=sum(j['id'] in live for j in old if j['hardware']==hardware)
   remaining=remaining or bool(count)
   available=limit-count
   assert available>=1, 'Expansion requires at least one additional slot'
   job=groups.get(hardware)
   if job and previous.get(hardware)!=available:
    subprocess.run(['scontrol','update','JobId='+job,'ArrayTaskThrottle='+str(available)],check=True)
    previous[hardware]=available;print(hardware,job,'concurrency',available,flush=True)
  if not remaining:return
  time.sleep(30)
if __name__=='__main__':main()
