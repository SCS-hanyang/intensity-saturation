import pathlib,json,hashlib,csv,os,sys,shutil,concurrent.futures,datetime
B=pathlib.Path('/path/to/outputs/generated_50k/cfgpp_sweep')
S=pathlib.Path('/path/to/Intensity_Saturation/major/11_rank_and_zmax_sweeps/source/cfgpp_sweep')
A=S/'image_cleanup_20261016'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def preserved():
    return sorted([p for p in S.rglob('*') if p.is_file() and A not in p.parents]+[p for p in B.rglob('*') if p.is_file() and 'images' not in p.relative_to(B).parts])
protocol=json.loads((S/'protocol.json').read_text())
targets=[B/t['run']/'images' for t in protocol['tasks']]
assert len(targets)==36 and len(set(targets))==36
if sys.argv[1]=='prepare':
    assert all(p.is_dir() and not p.is_symlink() for p in targets)
    before={str(p):sha(p) for p in preserved()}
    (A/'preserved_sha256.json').write_text(json.dumps(before,indent=2))
    deps={}
    for name,expected in protocol['dependencies'].items():
        p=pathlib.Path(name);actual=sha(p);assert actual==expected,(name,'dependency changed')
        deps[name]=actual
        if p.suffix in ['.py','.sh','.json']:
            dest=A/'code_snapshot'/p.relative_to('/');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    for p in S.iterdir():
        if p.is_file():
            dest=A/'code_snapshot'/p.relative_to('/');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    (A/'dependency_verification.json').write_text(json.dumps(deps,indent=2))
    total=allocated=0
    with (A/'image_sha256.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['relative_path','bytes','allocated_bytes','sha256'])
        for d in targets:
            rows=list(csv.DictReader((d.parent/'manifest.csv').open()))
            files=[d.parent/r['image'] for r in rows]
            assert len(files)==20000 and set(files)==set(d.rglob('*.png'))
            def entry(p):
                assert p.is_file() and not p.is_symlink() and d in p.parents
                st=p.stat();return [str(p.relative_to(B)),st.st_size,st.st_blocks*512,sha(p)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                for row in pool.map(entry,files):w.writerow(row);total+=1;allocated+=row[2]
            f.flush();print('Hashed',d.parent.name,total,flush=True)
    (A/'plan.json').write_text(json.dumps(dict(targets=list(map(str,targets)),count=total,allocated_bytes=allocated,created=datetime.datetime.now().isoformat(),note='Current package list is a deletion-time snapshot; original runtime and session boundaries remain in configs/logs. Hashes enable comparison, not image restoration.'),indent=2))
    print('PREPARED',total,allocated,flush=True)
elif sys.argv[1]=='delete':
    plan=json.loads((A/'plan.json').read_text());assert plan['targets']==list(map(str,targets)) and plan['count']==720000
    before=json.loads((A/'preserved_sha256.json').read_text())
    assert {str(p):sha(p) for p in preserved()}==before,'preserved files changed'
    for d in targets:
        assert d.is_dir() and not d.is_symlink() and d.parent.parent==B
        assert len(list(d.rglob('*.png')))==20000
    start=os.statvfs(B)
    for d in targets:shutil.rmtree(d);print('Removed',d,flush=True)
    assert all(not d.exists() for d in targets)
    assert {str(p):sha(p) for p in preserved()}==before
    end=os.statvfs(B)
    report=dict(status='complete',removed_images=plan['count'],removed_directories=36,image_allocated_bytes=plan['allocated_bytes'],preserved_files_verified=len(before),free_space_change_bytes=end.f_bavail*end.f_frsize-start.f_bavail*start.f_frsize,finished=datetime.datetime.now().isoformat())
    (A/'completion.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
