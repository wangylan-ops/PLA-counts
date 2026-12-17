import fs from 'node:fs/promises';
import {Workbook} from '@oai/artifact-tool';
const root='/Users/yanlanwang/Documents/Codex/2026-10-28/can',out=`${root}/outputs/PLA4_foci`;
const data=JSON.parse(await fs.readFile(`${root}/work/pla4/results.json`)),manifest=JSON.parse(await fs.readFile(`${root}/work/pla4_manifest.json`));
const order=new Map(manifest.map((r,i)=>[r.field,i]));
data.nuclei.sort((a,b)=>order.get(a.field)-order.get(b.field)||a.nucleus_id-b.nucleus_id);data.summary.sort((a,b)=>order.get(a.field)-order.get(b.field));
if(data.summary.length!==40||new Set(data.summary.map(r=>r.field)).size!==40)throw Error('Field coverage mismatch');
for(const s of data.summary){const r=data.nuclei.filter(r=>r.field===s.field),inc=r.filter(r=>r.included);if(r.length!==s.candidate_nuclei||inc.length!==s.included_nuclei||inc.reduce((a,v)=>a+v.foci_count,0)!==s.total_foci)throw Error(`Mismatch ${s.field}`);}
const groups=[...new Set(data.summary.map(r=>r.group))].map(group=>{
 const fields=data.summary.filter(r=>r.group===group),cells=data.nuclei.filter(r=>r.group===group&&r.included),total=cells.reduce((a,r)=>a+r.foci_count,0),means=fields.map(r=>r.mean_foci_per_nucleus);
 const mean=means.reduce((a,b)=>a+b,0)/means.length;
 return {group,fields:fields.length,included_nuclei:cells.length,total_foci:total,pooled_mean_foci_per_nucleus:Number((total/cells.length).toFixed(3)),mean_of_field_means:Number(mean.toFixed(3)),sd_of_field_means:Number(Math.sqrt(means.reduce((a,b)=>a+(b-mean)**2,0)/(means.length-1)).toFixed(3))};
});
async function save(name,records){
 const headers=Object.keys(records[0]),rows=records.map(r=>headers.map(h=>r[h]??null)),w=Workbook.create(),s=w.worksheets.add('Data');
 s.getRangeByIndexes(0,0,rows.length+1,headers.length).values=[headers,...rows];w.recalculate();
 const esc=v=>{const t=String(v??'');return /[",\r\n]/.test(t)?'"'+t.replaceAll('"','""')+'"':t;};
 const values=s.getUsedRange().values;
 await fs.writeFile(`${out}/${name}`,values.map(r=>r.map(esc).join(',')).join('\r\n')+'\r\n');
 const check=await Workbook.fromCSV(await fs.readFile(`${out}/${name}`,'utf8'),{sheetName:'Check'});
 if(check.worksheets.getItemAt(0).getUsedRange().values.length!==rows.length+1)throw Error('CSV roundtrip mismatch');
 console.log(name,rows.length,'rows verified');
}
await save('PLA4_per_nucleus.csv',data.nuclei);
await save('PLA4_field_summary.csv',data.summary);
await save('PLA4_group_summary.csv',groups);
console.log(JSON.stringify({groups,total_candidates:data.nuclei.length,included:data.nuclei.filter(r=>r.included).length,total_foci:data.summary.reduce((a,r)=>a+r.total_foci,0)},null,2));
await fs.writeFile(`${root}/work/pla4/final_totals.json`,JSON.stringify({groups,total_candidates:data.nuclei.length,included:data.nuclei.filter(r=>r.included).length,total_foci:data.summary.reduce((a,r)=>a+r.total_foci,0)},null,2));
