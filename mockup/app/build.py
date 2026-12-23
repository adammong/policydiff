"""Build the whole app into one offline page, site/index.html. Examples whose recording is missing are left out."""
import base64,os,sys
# --public leaves out recordings whose licence doesn't allow republishing them.
PUBLIC='--public' in sys.argv;PRIVATE={'getup','groot'}
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R='../../';rd=lambda p:open(p,encoding='utf8').read()
esc=lambda s:s.replace('</script','<\\/script')
three=esc(rd(R+'policydiff/three.min.js'));code='\n'.join(esc(rd(f)) for f in['shell.js','data.js','model.js','draw.js','world.js','app.js'])
head='<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="dark"><link rel="icon" href="data:,"><title>PolicyDiff</title><style>'+rd('fonts/embed.css')+rd('style.css')+'</style></head><body>\n'+rd('body.html')
ids=['simreal','shelf','groot','humanoid','getup','quadruped','bimanual','arm','so101']
skip=[i for i in ids if not os.path.exists(f'data/{i}.json.gz') or PUBLIC and i in PRIVATE];ids=[i for i in ids if i not in skip]
d=''.join(f'<script type="application/x-policydiff" data-id="{i}">{base64.b64encode(open(f"data/{i}.json.gz","rb").read()).decode()}</script>\n' for i in ids)
import json;th=json.load(open('data/thumbs.json')) if os.path.exists('data/thumbs.json') and '--no-thumbs' not in sys.argv else {};th={i:th[i] for i in ids if i in th}
if th: d='<script type="application/json" id="thumbs">'+json.dumps(th,ensure_ascii=False).replace('</','<\\/')+'</script>\n'+d
s=head+'<!--DATA-->'+d+'<script id="three">'+three+'</script>\n<script>'+code+'</script></body></html>'
os.makedirs('../site',exist_ok=True);open('../site/index.html','w',encoding='utf8').write(s);print('site/index.html',len(s)//1024,'KB','without '+', '.join(skip) if skip else '')
