"""Read cached progress without traversing hundreds of thousands of images."""
import json
import common as c

def main():
    records=[]
    for t in c.tasks():
        run=c.OUT/t['run']; cfg=run/'config.json'; progress=run/'progress.json'
        config=json.loads(cfg.read_text()) if cfg.exists() else {}
        info=json.loads(progress.read_text()) if progress.exists() else {}
        result=c.HERE/'results'/t['run']/'metrics.json'
        records.append(dict(run=t['run'],status='evaluated' if result.exists() else config.get('status','pending'),
            generated=20000 if config.get('status')=='complete' else info.get('total_present',0),
            images_per_second=info.get('images_per_second'),updated_at=info.get('updated_at')))
    print(json.dumps(dict(submission=json.loads((c.HERE/'submission.json').read_text()),
        total_generated=sum(r['generated'] for r in records),target=720000,
        evaluated=sum(r['status']=='evaluated' for r in records),methods=records),indent=2))

if __name__=='__main__':
    main()
