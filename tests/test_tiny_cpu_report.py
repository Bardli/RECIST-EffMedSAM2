import csv
import json
import pytest
from utils.cpu_report import CPU_COLUMNS, project, export_cpu_report
from utils.csv_io import RESULT_COLUMNS
from utils.run_metrics import FIELDS
from utils.stage_timer import StageTimers
from scripts.collect_tiny_cpu23 import collect


def example():
    row=dict.fromkeys(RESULT_COLUMNS,'1.0')
    row.update(dataset='EAY131',case_id='source',lesion_id='9',model_name='EffMedSAM2',device='cpu',dice_score='0.0000')
    rec=dict(status='ok',dataset='EAY131',case_id='source',model_name='EffMedSAM2',device='cpu',
             rows=[dict(gt_id=9,recist_id=9,prediction_id=9,status='predicted_empty',gt_voxels=45)])
    scope=dict(input_name='source.npz',dataset='EAY131',source_sample_id='public',gt_voxels={'9':45})
    return row,rec,scope


def write(path,cols,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,cols);w.writeheader();w.writerows(rows)


def test_fake_clock_nested_exception():
    s=StageTimers(True,clock=iter([0,10,20,50]).__next__)
    with pytest.raises(ValueError),s.stage('parent'),s.stage('child'):
        raise ValueError
    assert s.report()=={'parent':{'seconds':5e-8,'calls':1},'child':{'seconds':1e-8,'calls':1}}
    off=StageTimers(False,clock=lambda:1/0)
    assert off.call('f',int,'3')==3 and not off.report()


@pytest.mark.parametrize('field,bad',[('model_run_time',''),('model_run_time_AUC_RAM','inf'),('dice_score',-1),('device','cuda')])
def test_fail_closed(field,bad):
    row,_,_=example();row[field]=bad
    with pytest.raises(ValueError): project(row)


def test_scope_and_collect(tmp_path):
    r,rec,s=example(); path=tmp_path/'EAY131'/'task'/'base';path.mkdir(parents=True)
    native=path/'results.csv'
    write(native,RESULT_COLUMNS,[dict(r,lesion_id='1'),r])
    report=export_cpu_report(native,[rec],s)
    with pytest.raises(FileExistsError): export_cpu_report(native,[rec],s)
    rr=next(csv.DictReader(report.open()))
    assert list(rr)==CPU_COLUMNS and len(rr)==23 and rr['dice_score']=='0.0000' and rr['case_id']=='public'
    plan=tmp_path/'plan.csv'
    ro=dict(dataset='EAY131',input_task='task',route='base',source_sample_id='public',mask_id='9')
    write(plan,ro,[ro]);dest=tmp_path/'paper.csv'
    meta=dict(schema='tiny-cpu23-timing-v1',input_task='task',dataset='EAY131',route='base',source_sample_id='public',retained_rows=1,executed_rows=2,sparse_label_io=True)
    (path/'report_timers.json').write_text(json.dumps(dict(invocation=meta,**{k: {'calls':1} for k in
        ('read_benchmark_roster','write_cpu23_csv','write_native_csv','write_metrics_json')})))
    assert collect(plan,'EAY131',tmp_path,dest)==1 and dest.read_text()==report.read_text()
    write(plan,ro,[ro,dict(ro,mask_id='11')])
    with pytest.raises(ValueError): collect(plan,'EAY131',tmp_path,tmp_path/'missing.csv')
    assert not (tmp_path/'missing.csv').exists()


@pytest.mark.parametrize('bad',['missing','wrongvox','wrongid','duplicate','failed'])
def test_refuse_partial(tmp_path,bad):
    row,r,s=example();p=tmp_path/'results.csv'
    if bad=='missing': s['gt_voxels']['101']=55
    elif bad=='wrongvox': r['rows'][0]['gt_voxels']=4
    elif bad=='wrongid': r['rows'][0]['prediction_id']=1
    elif bad=='failed': r['status']='failed'
    write(p, RESULT_COLUMNS, [row,row] if bad=='duplicate' else [row])
    with pytest.raises(ValueError): export_cpu_report(p,[r],s)
    assert not (tmp_path/'results_cpu23.csv').exists()
