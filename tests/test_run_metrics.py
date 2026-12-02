import unittest
from utils.run_metrics import derive,FIELDS
def rec():
    return dict(phase_spans={'model_loading_time':[(.5,1.5)],'image_preprocessing_time':[(3,4)],'model_inference_time':[(3.5,5)]},samples={'seconds':list(range(8)),'ram_mb':[0,1,2,3,4,5,100,1]})
class TestRunMetrics(unittest.TestCase):
    def test_union_and_clip(self):
        # Integrate y=t over [.5,1.5] and [3,5], with one overlapping phase.
        # The 100 MiB sample is excluded, as is the gap (1.5,3).
        self.assertEqual(tuple(derive(rec()).values()),(3,5,9))
    def test_post_and_save(self):
        d=rec();d['phase_spans']['postprocessing_time']=[(5,6)];d['phase_spans']['output_saving_time']=[(6,7)]
        self.assertEqual(tuple(derive(d).values()),(4,100,61.5))
    def test_bad_or_missing(self):
        for edit in (lambda d:d['phase_spans'].pop('model_inference_time'),lambda d:d['samples']['seconds'].__setitem__(0,2),lambda d:d.update(postprocess='moving_centroid'),lambda d:d['samples']['ram_mb'].pop()):
            d=rec();edit(d)
            with self.assertRaises(ValueError):derive(d)
    def test_no_imaginary_sampled_peak(self):
        d=rec(); d['phase_spans']={k:[(.1,.2)] for k in d['phase_spans']}
        with self.assertRaises(ValueError):derive(d)
if __name__=='__main__':unittest.main()


def test_lesion_rows_repeat_scan_metrics_without_reallocating_wall_or_dice():
    from utils.csv_io import records_to_rows
    r = rec()
    r.update(status='ok', case_id='synthetic', spacing_xyz=[1, 1, 1],
             rows=[{'gt_id': 1, 'recist_id': 1}, {'gt_id': 2, 'recist_id': 2}],
             metrics={'total_end_to_end_time_including_io_s': 8.5})
    without = [{k: v for k, v in row.items() if k not in FIELDS}
               for row in records_to_rows([{**r, 'samples': {}}])]
    with_run = records_to_rows([r])
    assert tuple(derive(r).values()) == (3, 5, 9)
    assert [tuple(row[k] for k in FIELDS) for row in with_run] == [(3, 5, 9)] * 2
    assert [{k: v for k, v in row.items() if k not in FIELDS} for row in with_run] == without
    assert sum(row['total_end_to_end_time_including_io_s'] for row in with_run) == 8.5


def test_incomplete_trace_preserves_old_columns_with_unavailable_fields():
    from utils.csv_io import records_to_rows
    d = rec()
    d['phase_spans'].pop('model_inference_time')
    row, = records_to_rows([dict(**d, status='ok', case_id='synthetic',
                                  metrics={'total_end_to_end_time_including_io_s': 5.5})])
    assert row['total_end_to_end_time_including_io_s'] == 5.5
    assert all(row[k] == '' for k in FIELDS)
