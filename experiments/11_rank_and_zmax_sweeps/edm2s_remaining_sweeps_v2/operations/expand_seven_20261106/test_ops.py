import unittest
from runner import choose_batch
from adopt import allocation
class Safety(unittest.TestCase):
 def test_existing_batch_survives_faster_new_hardware_policy(self):
  self.assertEqual(choose_batch({'signature':{'batch':256}},None,{'batch':1024}),(256,'existing_config'))
 def test_saved_decision_survives_hardware_move(self):
  self.assertEqual(choose_batch(None,{'batch':512},{'batch':1024}),(512,'saved_execution'))
 def test_changed_resume_batch_is_rejected(self):
  with self.assertRaises(AssertionError):choose_batch({'signature':{'batch':256}},{'batch':512},{'batch':1024})
 def test_new_run_uses_validated_batch(self):
  self.assertEqual(choose_batch(None,None,{'batch':1024}),(1024,'hardware_tuning'))
 def test_balancing_retains_live_tasks_and_covers_remainder(self):
  live=[{'task':i,'hardware':'a40'} for i in [1,2,3]]+[{'task':0,'hardware':'blackwell'}]
  todo=set(range(36))-{0,1,2,3}
  g=allocation(todo,live,{'a40':3.2,'blackwell':8.4},{i:20000 for i in range(36)})
  self.assertEqual(set(g['a40'])|set(g['blackwell']),todo)
  self.assertFalse(set(g['a40'])&set(g['blackwell']))
  self.assertGreater(len(g['blackwell']),len(g['a40']))
 def test_resume_avoids_unvalidated_destination(self):
  g=allocation([5],[],{'a40':3.2,'blackwell':8.4},{5:20000},{5:{'a40'}})
  self.assertEqual(g['a40'],[5]);self.assertEqual(g['blackwell'],[])
if __name__=='__main__':unittest.main()
