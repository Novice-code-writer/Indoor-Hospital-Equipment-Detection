import fs from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import os from 'node:os';import path from 'node:path';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';
const here=fileURLToPath(new URL('.',import.meta.url));
const root=fileURLToPath(new URL('../../../',import.meta.url));
const completion=process.argv.includes('--completion');
const p=JSON.parse(await fs.readFile(root+'outputs/revision/materials/'+(completion?'completion_payload.json':'table_payload.json'),'utf8'));
const dir=await fs.mkdtemp(path.join(os.tmpdir(),'jove_consolidated_'));
const col=n=>String.fromCharCode(64+n);const layout=[];
for(const t of p.tables){
 const wb=Workbook.create(),s=wb.worksheets.add('Table '+t.n);
 const count=Math.max(...t.panels.map(x=>x.headers.length));const last=col(count+1);
 const usedLast=4+t.panels.reduce((total,pp)=>total+pp.rows.length+6+(pp.label?1:0),0);
 s.showGridLines=false;
 s.getRange(`A1:${last}${usedLast}`).format.font={name:'Times New Roman',size:9,color:'#000000'};
 s.getRange(`A1:${last}${usedLast}`).format.horizontalAlignment='center';
 s.getRange(`A1:${last}${usedLast}`).format.verticalAlignment='center';
 s.getRange(`A1:${last}${usedLast}`).format.rowHeight=16;
 s.getRange(`A1:A${usedLast}`).format.columnWidth=3;
 const widths=Array(count).fill(22);widths[0]=31;
 if(count>=7)widths[0]=25;
 for(let i=0;i<count;i++)s.getRange(`${col(i+2)}1:${col(i+2)}${usedLast}`).format.columnWidth=widths[i];
 s.mergeCells(`B3:${last}3`);s.getRange('B3').values=[[t.title]];
 s.getRange('B3').format.font={name:'Times New Roman',size:10.5};s.getRange('B3').format.rowHeight=28;
 let cursor=5;const panels=[];
 for(const pp of t.panels){
  if(pp.label){s.mergeCells(`B${cursor}:${last}${cursor}`);s.getRange(`B${cursor}`).values=[[pp.label]];s.getRange(`B${cursor}`).format.horizontalAlignment='left';s.getRange(`B${cursor}`).format.rowHeight=20;cursor++;}
  const start=cursor,end=cursor+pp.rows.length,endcol=col(pp.headers.length+1);
  s.getRange(`B${start}:${endcol}${start}`).values=[pp.headers];s.getRange(`B${start}:${endcol}${start}`).format.wrapText=true;s.getRange(`B${start}`).format.rowHeight=32;
  s.getRange(`B${start}:${endcol}${start}`).format.borders={top:{style:'thick',color:'#000000'},bottom:{style:'medium',color:'#000000'}};
  s.getRange(`B${start+1}:${endcol}${end}`).values=pp.rows;s.getRange(`B${start+1}:${endcol}${end}`).format.rowHeight=22;
  for(let ci=0;ci<pp.headers.length;ci++)s.getRange(`${col(ci+2)}${start+1}:${col(ci+2)}${end}`).setNumberFormat(pp.formats[ci]);
  s.getRange(`B${end}:${endcol}${end}`).format.borders={bottom:{style:'thick',color:'#000000'}};
  const note=end+2;s.mergeCells(`B${note}:${last}${note+2}`);s.getRange(`B${note}`).values=[[pp.notes.join(' ')]];
  s.getRange(`B${note}:${last}${note+2}`).format.wrapText=true;s.getRange(`B${note}:${last}${note+2}`).format.horizontalAlignment='left';s.getRange(`B${note}:${last}${note+2}`).format.verticalAlignment='top';s.getRange(`B${note}:${last}${note+2}`).format.rowHeight=18;
  panels.push({start,end,endcol});cursor=note+4;
 }
 wb.recalculate();
 const preview=await wb.render({sheetName:s.name,range:`A1:${last}${cursor-1}`,scale:1.25,format:'png'});
 await fs.writeFile(path.join(dir,`Table_${t.n}.png`),new Uint8Array(await preview.arrayBuffer()));
 await (await SpreadsheetFile.exportXlsx(wb)).save(p.out+'/'+t.filename);
 layout.push({file:t.filename,sheet:s.name,last,cursor,panels});
}
await fs.writeFile(root+'outputs/revision/records/'+(completion?'supplementary_completion_20261217':'table_consolidation_20261217')+'/layout.json',JSON.stringify(layout,null,2));
console.log('Preview folder: '+dir);
