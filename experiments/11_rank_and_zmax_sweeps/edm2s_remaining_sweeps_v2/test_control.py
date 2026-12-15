"""CPU tests for resume integrity and destructive-action scope."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import common as c
import generate
import report
import workflow

class Controls(unittest.TestCase):
    def test_array_job_filter(self):
        with patch.object(workflow,'known_jobs',return_value={'100'}),patch.object(workflow,'command',return_value='100|100_2|RUNNING|ours\n200|200_0|RUNNING|other'):
            self.assertEqual(workflow.live_jobs(),[['100','100_2','RUNNING','ours']])

    def test_batch_commit_and_missing_image(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);p=root/'images/a.png';p.parent.mkdir();p.write_bytes(b'png')
            rows=[dict(image='images/a.png')];sig={'batch':32}
            self.assertFalse(generate.valid_batch(root,0,rows,sig))
            c.atomic_json(root/'batches/00000.json',dict(signature=sig,files=[dict(image='images/a.png',bytes=3)]))
            self.assertTrue(generate.valid_batch(root,0,rows,sig))
            p.write_bytes(b'bad-size')
            self.assertFalse(generate.valid_batch(root,0,rows,sig))
            with self.assertRaises(AssertionError):generate.valid_batch(root,0,rows,{'batch':64})

    def test_cleanup_rejects_wrong_root(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'images';work=root/'interval/report';work.mkdir(parents=True)
            c.atomic_json(work/'cleanup_plan.json',dict(method='interval',root='/path/to/outputs',runs=[]))
            with patch.object(c,'ROOT',root),patch.object(c,'IMAGE_ROOT',out):
                with self.assertRaises(AssertionError):report.finalize('interval')

    def test_cleanup_requires_complete_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with patch.object(c,'ROOT',root),patch.object(report,'validate',side_effect=AssertionError('missing metrics')):
                with self.assertRaises(AssertionError):report.finalize('fdg')
                self.assertFalse((root/'fdg/report/cleanup_plan.json').exists())

    def test_exclusive_lock_and_release(self):
        with tempfile.TemporaryDirectory() as folder:
            with c.run_lock(folder):
                with self.assertRaises(FileExistsError):
                    with c.run_lock(folder):pass
            self.assertFalse((Path(folder)/'.active_lock').exists())

if __name__=='__main__':unittest.main()
