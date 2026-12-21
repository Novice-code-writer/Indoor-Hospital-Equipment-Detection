import fs from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {FileBlob,SpreadsheetFile} from '@oai/artifact-tool';
const root=fileURLToPath(new URL('../../../',import.meta.url));
const out=root+'outputs/revision/records/source_completion_20261218/';
const plans=JSON.parse(await fs.readFile(out+'spreadsheet_plan.json','utf8'));
const apply=process.argv.includes('--apply');
const final=process.argv.includes('--final');
for(let i=0;i<plans.length;i++){
 const p=plans[i];const w=await SpreadsheetFile.importXlsx(await FileBlob.load(p.path));
 const s=w.worksheets.getItem(p.sheet);
 if(apply){for(const e of p.edits){const r=s.getRange(e.cell);r.values=[[e.value]];r.setNumberFormat(e.format);}w.recalculate();}
 const image=await w.render({sheetName:p.sheet,range:p.range,scale:1.15,format:'png'});
 await fs.writeFile(out+`${final?'final':apply?'after':'before'}_${i}.png`,new Uint8Array(await image.arrayBuffer()));
 if(apply)await(await SpreadsheetFile.exportXlsx(w)).save(out+`authored_${i}.xlsx`);
}
console.log(apply?'Authored four scoped workbook repairs.':'Rendered four existing workbooks.');
