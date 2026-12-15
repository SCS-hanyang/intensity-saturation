"""Adopt the fastest batch passing the user-authorized change-frequency screen."""
import json
import subprocess
import sys
from pathlib import Path
import common as c
from visual_policy import assess, LIMITS
OLD=c.ROOT.with_name('edm2s_remaining_sweeps')
TUNING=OLD/'perceptual_tuning'

# These eight worst-LPIPS panels per method were inspected by the assistant.
# Historical review notes below predate the updated speed-first instruction.
# The frequency policy supersedes their former accept/reject decisions.
MANUAL_128={
 'interval':dict(accepted=True,reason='Worst cases preserve dog/lizard identity, pose and composition; differences are texture and small contours.'),
 'fdg':dict(accepted=True,reason='Worst cases preserve scene, subjects and geometry; changes are small shading/texture details.'),
 'epcfg':dict(accepted=True,reason='Worst bird/duck cases preserve subject, pose and composition; minor feather/edge changes.'),
 'rescale':dict(accepted=False,reason='class 66 seed 10596 changes snake eye and head structure; LPIPS .3187, SSIM .6308.')}

MANUAL_64={'rescale':dict(accepted=True,reason='Eight worst cases inspected, including full-resolution snake close-up: eye remains open, head shape/pose/composition preserved; changes are scale texture and small contours. This is materially smaller than the rejected b128 eye change.')}

def main():
    assert not (c.ROOT/'submissions.json').exists(), 'New revision already submitted'
    summaries={b:json.loads((TUNING/f'b{b}/visual_summary.json').read_text()) for b in [64,128,256,512]}
    baseline=json.loads((OLD/'benchmark/b32.json').read_text())
    chosen={};review={}
    for method in c.METHODS:
        b32=next(m for m in baseline['measurements'] if m['method']==method)
        candidates=[dict(batch=32,measurement=b32,reference_file=str(OLD/'benchmark'/f'b32_{method}_reference.pt'),decision='Exact original batch fallback')]
        evidence=[]
        for batch in [64,128,256,512]:
            item=next(m for m in summaries[batch]['results'] if m['method']==method)
            manual=MANUAL_128[method] if batch==128 else MANUAL_64.get(method) if batch==64 else None
            frequency=assess(item.get('per_image',[]),item.get('summary',{}))
            accepted=frequency['accepted']
            evidence.append(dict(batch=batch,automatic_pass=item['passed'],accepted=accepted,summary=item.get('summary'),
                earlier_manual_review=manual,frequency_screen=frequency,
                source=str(TUNING/f'b{batch}/visual_summary.json'),source_sha256=c.sha(TUNING/f'b{batch}/visual_summary.json')))
            if accepted:
                info=json.loads((TUNING/f'b{batch}/{method}.json').read_text())
                candidates.append(dict(batch=batch,measurement=info['measurement'],reference_file=info['pixels_file'],
                    decision=f"Fastest eligible measured batch; large changes {frequency['large_count']}/{frequency['n_pairs']}"))
        best=max(candidates,key=lambda x:x['measurement']['images_per_second'])
        m=best['measurement'];ref=best['reference_file']
        chosen[method]=dict(batch=best['batch'],images_per_second=m['images_per_second'],mean_png_bytes=m['mean_png_bytes'],
            decode_batch=16,png_compress_level=1,writer_workers=4,reference_file=ref,reference_sha256=c.sha(ref),decision=best['decision'])
        review[method]=dict(selected_batch=best['batch'],candidates=evidence)
    c.atomic_json(c.ROOT/'visual_review.json',dict(user_policy='Use four A40 GPUs; prioritize speed unless substantial image changes are frequent. Rare outliers do not veto a candidate.',
        old_protocol_sha256=c.sha(OLD/'protocol.json'),methods=review,
        interpretation='128 paired examples per method; this is an empirical visual screen, not a proof for all seeds or a distribution-quality equivalence test.',
        frequency_limits=LIMITS))
    # Freeze a separate revision. Historical outputs/configuration remain untouched.
    subprocess.run([sys.executable,str(c.ROOT/'prepare.py')],check=True)
    c.atomic_json(c.ROOT/'selection.json',dict(methods=chosen,hardware='a40',protocol_sha256=c.sha(c.ROOT/'protocol.json'),
        visual_review_sha256=c.sha(c.ROOT/'visual_review.json'),generation_hours_4gpus=sum(720000/x['images_per_second']/14400 for x in chosen.values()),
        note='Generation estimate excludes evaluation, queue, prefix preparation and loading; visually validated batch sizes.'))
    # The old production array is held; cancel only the remaining old dependency chain.
    old_records=json.loads((OLD/'submissions.json').read_text())
    old_ids={str(j['job']) for rec in old_records for j in rec['jobs']}
    lines=subprocess.check_output(['squeue','-h','-r','-u','user','-o','%F|%i|%T'],text=True).splitlines()
    live=[line.split('|') for line in lines if line.split('|')[0] in old_ids]
    assert all(x[2]=='PENDING' for x in live), 'Old live GPU stage must checkpoint before adoption'
    c.atomic_json(OLD/'PAUSE',dict(reason='Superseded by visually reviewed batch settings',new_root=str(c.ROOT)))
    parents=sorted({x[0] for x in live})
    if parents:
        cancelled=subprocess.run(['scancel',*parents],text=True,capture_output=True)
        if cancelled.returncode:
            remaining=subprocess.check_output(['squeue','-h','-u','user','-o','%F'],text=True).splitlines()
            assert not (set(remaining)&set(parents)), cancelled.stderr
    print('SELECTED',json.dumps(chosen,indent=2),flush=True)
    subprocess.run([sys.executable,str(c.ROOT/'workflow.py'),'submit','--gpu','a40'],check=True)

if __name__=='__main__':main()
