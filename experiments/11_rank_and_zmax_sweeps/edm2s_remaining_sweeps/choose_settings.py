"""Choose fastest validated batch per method; never fall through failed tests."""
import json
import common as c

def main():
    records=[json.loads((c.ROOT/'benchmark'/f'b{b}.json').read_text()) for b in [32,64,128]]
    for rec in records:
        assert rec['status']=='complete' and rec['protocol_sha256']==c.sha(c.ROOT/'protocol.json')
        assert all(x.get('reference_exact',True) for x in rec['checks'])
    methods={}
    for method in c.METHODS:
        candidates=[m for rec in records for m in rec['measurements'] if m['method']==method and m['eligible']]
        assert candidates, f'No numerically validated candidate for {method}'
        best=max(candidates,key=lambda m:m['images_per_second'])
        methods[method]=dict(batch=best['batch'],images_per_second=best['images_per_second'],
            mean_png_bytes=best['mean_png_bytes'],decode_batch=16,png_compress_level=1,writer_workers=4)
    hardware='a40' if 'A40' in records[0]['gpu'] else 'blackwell'
    assert all(('A40' in rec['gpu'])==(hardware=='a40') for rec in records)
    result=dict(methods=methods,hardware=hardware,protocol_sha256=c.sha(c.ROOT/'protocol.json'),
        benchmark_sha256={str(c.ROOT/'benchmark'/f'b{b}.json'):c.sha(c.ROOT/'benchmark'/f'b{b}.json') for b in [32,64,128]},
        generation_hours_3gpus=sum(720000/m['images_per_second']/10800 for m in methods.values()),
        note='Warm benchmark extrapolation, excludes evaluation, queue, model loads and one-time interval prefix preparation.',
        criteria=dict(relative_latent_rmse_max=.001,pixel_mean_abs_max=.1,pixel_max_abs_max=3))
    dest=c.ROOT/'selection.json'
    if dest.exists():assert json.loads(dest.read_text())==result, 'Selection already frozen'
    else:c.atomic_json(dest,result)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
