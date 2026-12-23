"""Build the whole app into one offline page, site/index.html. Examples whose recording is missing are left out."""
import base64,os,sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R='../../';rd=lambda p:open(p,encoding='utf8').read()
esc=lambda s:s.replace('</script','<\\/script')
three=esc(rd(R+'policydiff/three.min.js'));code='\n'.join(esc(rd(f)) for f in['shell.js','data.js','draw.js','world.js','app.js'])
head='<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="dark"><link rel="icon" href="data:,"><title>PolicyDiff</title><style>'+rd('fonts/embed.css')+rd('style.css')+'</style></head><body>\n'+rd('body.html')
ids=['simreal','shelf','groot','humanoid','getup','quadruped','bimanual','arm','so101']
skip=[i for i in ids if not os.path.exists(f'data/{i}.json.gz')];ids=[i for i in ids if i not in skip]
d=''.join(f'<script type="application/x-policydiff" data-id="{i}">{base64.b64encode(open(f"data/{i}.json.gz","rb").read()).decode()}</script>\n' for i in ids)
s=head+'<!--DATA-->'+d+'<script id="three">'+three+'</script>\n<script>'+code+'</script></body></html>'
os.makedirs('../site',exist_ok=True);open('../site/index.html','w',encoding='utf8').write(s);print('site/index.html',len(s)//1024,'KB','without '+', '.join(skip) if skip else '')
