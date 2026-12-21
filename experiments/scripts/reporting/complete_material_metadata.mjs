import fs from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {FileBlob,SpreadsheetFile} from '@oai/artifact-tool';
const root=fileURLToPath(new URL('../../../',import.meta.url));
const out=root+'outputs/revision/records/completion_20261218/';
const plan=JSON.parse(await fs.readFile(out+'material_plan.json','utf8'));
const apply=process.argv.includes('--apply');
const final=process.argv.includes('--final');
const w=await SpreadsheetFile.importXlsx(await FileBlob.load(plan.path));
const s=w.worksheets.getItem(plan.sheet);
if(apply){for(const e of plan.edits)s.getRange(e.cell).values=[[e.value]];
 // Expand only the two descriptions affected by longer current-host metadata.
 for(const row of [3,6])s.getRange(`A${row}:D${row}`).format.rowHeight=66;
 w.recalculate();}
const image=await w.render({sheetName:plan.sheet,range:'A1:D8',scale:1.1,format:'png'});
await fs.writeFile(out+`materials_${final?'final':apply?'after':'before'}.png`,new Uint8Array(await image.arrayBuffer()));
if(apply)await(await SpreadsheetFile.exportXlsx(w)).save(out+'materials_authored.xlsx');
console.log(apply?'Authored targeted material metadata.':'Rendered current material layout.');
