// Draw the pictures for the Examples menu into data/thumbs.json. Build with --no-thumbs first, then build again.
import { writeFileSync } from 'node:fs';
export default async (a, p) => {
  await a.size(1440, 900); await a.go(p); await a.ev("$('#exBtn').click()");
  for (let i = 0; i < 120 && await a.ev('return Object.keys(ready).length<tags.size'); i++) await a.sleep(500);
  await a.sleep(2500);
  const all = await a.ev(`return Object.fromEntries([...tags.keys()].filter(id=>ready[id]).map(id=>{const c=ready[id],cv=$('canvas',c.holder),o=document.createElement('canvas');o.width=480;o.height=Math.round(480*cv.height/cv.width);const x=o.getContext('2d');x.fillStyle=DEEP;x.fillRect(0,0,o.width,o.height);x.drawImage(cv,0,0,o.width,o.height);const[r,s]=c.eps[0].runs;return[id,{img:o.toDataURL('image/jpeg',.82),a:r.name,b:s.name}]}))`);
  writeFileSync('data/thumbs.json', JSON.stringify(all)); console.log(Object.keys(all).join(' '), Math.round(JSON.stringify(all).length / 1024), 'KB');
};
