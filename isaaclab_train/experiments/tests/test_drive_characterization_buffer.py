import csv
import io
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from drive_characterization_buffer import log_indices, phase_statistics, validation_error, write_phase_rows
from drive_characterization_common import CSV_FIELDS, Trial


class BufferTests(unittest.TestCase):
    def test_alignment_and_fields(self):
        trace=torch.zeros((25,11))
        trace[:,0]=.5;trace[:,7]=.6
        trace[:,8]=torch.arange(25)/100+15 # Cumulative angle beyond a native 4pi branch.
        trace[:,9]=trace[:,8]-4*torch.pi
        output=io.StringIO();writer=csv.DictWriter(output,fieldnames=CSV_FIELDS);writer.writeheader()
        trial=Trial(601,'sine',4.,.5,10.)
        count=write_phase_rows(writer,trace.numpy(),trial=trial,phase='sine',start_step=1200,
                              dt=1/1200,stride=12,enabled=True,origin=15.)
        rows=list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(count,3);self.assertEqual(log_indices(25,12),[11,23,24])
        self.assertEqual(log_indices(25,12,include_final=False),[11,23])
        self.assertAlmostEqual(float(rows[0]['time_s']),1.01)
        self.assertAlmostEqual(float(rows[0]['target_velocity_rad_s']),trial.target(6/1200))
        self.assertEqual(float(rows[0]['input_velocity_rad_s']),.5)
        self.assertAlmostEqual(float(rows[0]['velocity_rad_s']),.6,places=6)
        self.assertAlmostEqual(float(rows[-1]['trial_position_rad']),.24,places=5)
        self.assertEqual(rows[0]['passive_torque_nm'],'')
    def test_valid_limits_rest_and_nonfinite(self):
        trace=torch.zeros((12,11));state=torch.zeros((12,19));root=torch.zeros(1,3)
        trace[:,6]=30;trace[:,1]=9;trace[:,2]=6.28
        self.assertIsNone(validation_error(phase_statistics(trace,state,root,root,True).tolist()))
        trace[:,1:3]=0;trace[:,6]=0
        self.assertIsNone(validation_error(phase_statistics(trace,state,root,root,False).tolist()))
        for array,column in [(trace,0),(trace,2),(trace,8),(state,8)]:
            array[5,column]=float('nan')
            self.assertIn('non-finite',validation_error(phase_statistics(trace,state,root,root,False).tolist()))
            array[5,column]=0
        trace[2,2]=.1
        self.assertIsNotNone(validation_error(phase_statistics(trace,state,root,root,False).tolist()))
    def test_partial_csv_count_and_disabled_target(self):
        class Writer:
            rows=[]
            def writerow(self,row):
                if len(self.rows)==2:raise OSError('disk full')
                self.rows.append(row)
        writer=Writer();report={'rows':8}
        with self.assertRaises(OSError):
            write_phase_rows(writer,torch.zeros(12,11).numpy(),trial=Trial(1,'hold',1.,0.,5.),
                             phase='disabled_rest',start_step=0,dt=1/1200,stride=1,
                             enabled=False,origin=0.,report=report)
        self.assertEqual(report['rows'],10)
        self.assertTrue(all(row['target_velocity_rad_s'] is None for row in writer.rows))

if __name__=='__main__':unittest.main()
