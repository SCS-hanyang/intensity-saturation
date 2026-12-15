import tempfile,unittest
from pool_queue import Queue,plan

class PoolTests(unittest.TestCase):
    def test_single_worker_can_complete_every_stage(self):
        done=set();history=[]
        for _ in range(200):
            stage,tasks=plan(done.__contains__,[50000,100000,200000],24,lambda n:dict(passed=n==100000))
            history.append(stage)
            if not tasks:break
            done.add(tasks[0])
        self.assertEqual(stage,'complete')
        self.assertIn('encode_100000_23',done)
        self.assertNotIn('encode_200000_0',done)
        self.assertEqual(len([x for x in done if x.startswith('generate_')]),24)

    def test_late_worker_claims_different_ready_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=Queue(tmp,'test');b=Queue(tmp,'test')
            first=a.claim('encode_50000_0');self.assertIsNotNone(first)
            self.assertIsNone(b.claim('encode_50000_0'))
            second=b.claim('encode_50000_1');self.assertIsNotNone(second)
            b.finish('encode_50000_1',dict(worker=1));second.close()
            # Interrupting worker 0 releases its unfinished task for retry.
            first.close();retry=b.claim('encode_50000_0');self.assertIsNotNone(retry)
            b.finish('encode_50000_0',dict(worker=1));retry.close()
            self.assertIsNone(a.claim('encode_50000_0'))

    def test_covariance_waits_for_all_encoding_tasks_not_all_workers(self):
        done={'preflight',*[f'encode_50000_{i}' for i in range(23)]}
        stage,tasks=plan(done.__contains__,[50000,100000,200000],24,lambda n:dict(passed=False))
        self.assertEqual(tasks,['encode_50000_23'])
        done.add(tasks[0])
        stage,tasks=plan(done.__contains__,[50000,100000,200000],24,lambda n:dict(passed=False))
        self.assertEqual(tasks,['moments_50000_full','moments_50000_even','moments_50000_odd'])

    def test_failure_to_converge_prevents_generation(self):
        done=set()
        for _ in range(200):
            stage,tasks=plan(done.__contains__,[50000,100000,200000],24,lambda n:dict(passed=False))
            if not tasks:break
            done.add(tasks[0])
        self.assertEqual(stage,'threshold_not_met')
        self.assertFalse(any(x.startswith('generate_') for x in done))

if __name__=='__main__':unittest.main()
