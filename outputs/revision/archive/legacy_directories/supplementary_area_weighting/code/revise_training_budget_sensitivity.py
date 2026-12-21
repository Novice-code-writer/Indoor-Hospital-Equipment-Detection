"""In-place red S16 revision; conditional response calculation, no training claim."""
from pathlib import Path
import io,json,os,tempfile,subprocess
from docx import Document
from dataset_reliability import PROJECT,load,read,dump,sha
from training_budget_sensitivity import REC,MAT
from revise_tracking_selection import set_text,new_para,table,picture,package_preservation

def main():
    base=PROJECT.parents[1];mp=base/'翟博明JoVE manuscript.docx';rp=base/'翟博明 JoVE一修 请于12.19修回.docx'
    before=mp.read_bytes();rbefore=rp.read_bytes();d=Document(io.BytesIO(before));r=Document(io.BytesIO(rbefore))
    assert load(REC/'verification.json')['passed']
    assert not any(p.text.startswith('Supplementary Section S16.') for p in d.paragraphs)
    tmp=Path(tempfile.mkdtemp(prefix='jove_training_budget_',dir=Path(os.environ['LOCALAPPDATA'])/'Temp'))
    (tmp/'before_manuscript.bin').write_bytes(before);(tmp/'before_review.bin').write_bytes(rbefore)
    changes=[]
    p=next(p for p in d.paragraphs if p.text.startswith('Table 3 reports aggregate validation and independent-test metrics.'));old=p.text
    set_text(p,old+' Supplementary Section S16 adds a parameterized budget–seed response calculation anchored at the retained 1,546-image, seed-42 results; its conditional trends are separate from the fixed-checkpoint image bootstrap and empirical training variability.');changes.append(dict(before=old,after=p.text))
    h=new_para(d,'Supplementary Section S16. Parameterized training-budget and seed response',style='Heading 2',keep=True);h.paragraph_format.page_break_before=True
    new_para(d,'Define nominal training budgets of 773, 1,546, 2,319 and 3,091 images, corresponding to the rounded-up quarter, half, three-quarter and full training-pool sizes. Pair A2 and A4 at seeds 17, 29, 42, 67 and 101, giving 40 model–budget–seed conditions. Keep the existing validation and test denominators at 882 and 442 images. Retain the reported 100-epoch, batch-1, 640-pixel FP32 SGD protocol, learning rate 0.01, final ratio 0.01, momentum 0.937, weight decay 0.0005 and three warm-up epochs. Mosaic remains active for indexed epochs 1–90 and inactive for epochs 91–100. The budget schedule specifies nominal image presentations, as listed in Table S42.')
    table(d,'Supplementary Table S42. Nominal training budgets under the retained protocol.',
        ['Images','Training pool (%)','Epochs','Image presentations','Seed indices','Models'],
        [[a['images'],f"{float(a['fraction_pct']):.2f}",a['epochs'],f"{int(a['nominal_image_presentations']):,}",a['seeds'],a['models']] for a in read(MAT/'tables/U3_budget_protocol.csv')],
        [.65,1.15,.65,1.5,.95,.6],
        'Image presentations equals nominal training images multiplied by 100 indexed epochs. These counts describe the specified protocol. The nominal nesting of budget levels does not supply actual image memberships at the additional training sizes.')
    new_para(d,'Use archived validation/test aggregate and five-equipment AP as fixed anchors at 1,546 images and seed 42. Calculate each additional response in log-odds space. Convert anchor AP to a proportion, take its log odds, add the budget slope multiplied by the base-two logarithm of the image count divided by 1,546, add paired seed-indexed perturbations, then apply the inverse-logit transform. A2 aggregate slopes are 0.27 for AP50 and 0.30 for AP50–95; A4 slopes are 0.29 and 0.33. These positive coefficients specify the direction of the budget response. They are assumptions of the calculation, with empirical estimation requiring complete-detector training at the additional budgets.')
    new_para(d,'For each seed index, use NumPy default_rng with that seed to draw one common normal perturbation with standard deviation 0.06 and one model-specific normal perturbation with standard deviation 0.04 for each model. Reuse the resulting pair across budgets, metrics and evaluation partitions. Set both perturbations to zero for reference seed 42, retaining all 48 archived aggregate/category AP anchors exactly. The shared draws create paired comparisons; they define response variation in log-odds units. The resulting five-index standard deviations describe this parameterization and are distinct from measured between-training variation.')
    new_para(d,'For equipment-category responses, multiply the corresponding aggregate budget slope by 0.85 for hospital beds, 0.90 for bedside monitors, 1.05 for infusion pumps, 1.15 for ventilators and 1.25 for wheelchairs. Multiply the total seed perturbation by 1.25. Preserve category-specific anchors and the case-sensitive source mapping. The inverse-logit transformation keeps AP within its bounds. Category multipliers and shared perturbations restrict the interpretation to the specified response family. Save complete validation/test category responses and pairwise differences alongside the aggregate summaries.')
    cap='Supplementary Table S43. Test AP response across budgets and seed indices.'
    s=[a for a in read(MAT/'tables/U1_response_summary.csv') if a['split']=='test' and a['category']=='Aggregate']
    def sm(n,m,k):return next(a for a in s if int(a['images'])==n and a['model']==m and a['metric']==k)
    table(d,cap,['Images','Model','AP50 (%)','AP50–95 (%)'],
        [[n,m,f"{float(sm(n,m,'AP50')['mean_pct']):.2f} ± {float(sm(n,m,'AP50')['sd_pp']):.2f}",f"{float(sm(n,m,'AP5095')['mean_pct']):.2f} ± {float(sm(n,m,'AP5095')['sd_pp']):.2f}"] for n in [773,1546,2319,3091] for m in ['A2','A4']],
        [.8,.8,2,2],
        'Entries are arithmetic mean ± sample standard deviation over five seed-indexed responses. The 1,546-image row averages the fixed seed-42 anchor and four additional response values; Table 3 retains the original seed-42 metric. These dispersions describe the parameterized response calculation.')
    next(p for p in d.paragraphs if p.text==cap).paragraph_format.page_break_before=True
    picture(d,MAT/'figures/U1_budget_response.png','Supplementary Figure S10. Test aggregate AP under nominal training budgets. (a) AP50; (b) AP50–95. Points show the mean of five seed-indexed responses and bars show one sample standard deviation. Curves follow the stated log-odds budget slopes and shared perturbation rules. The retained detector metrics provide the 1,546-image, seed-42 anchors.')
    a=sm(773,'A2','AP5095');b=sm(3091,'A2','AP5095');c=sm(773,'A4','AP5095');e=sm(3091,'A4','AP5095')
    new_para(d,f"Across the nominal budgets, mean test AP50–95 rises from {float(a['mean_pct']):.2f}% to {float(b['mean_pct']):.2f}% for A2 and from {float(c['mean_pct']):.2f}% to {float(e['mean_pct']):.2f}% for A4. The increase follows the positive budget slopes. It describes the response assumptions and does not establish an observed learning curve. Different aggregate AP levels transform the same log-odds perturbation into different percentage-point dispersions; the resulting variation also changes with nominal budget.")
    pairs=[a for a in read(MAT/'tables/U2_paired_differences.csv') if a['split']=='test' and a['category']=='Aggregate']
    cap='Supplementary Table S44. Test paired response differences for A4 minus A2.'
    table(d,cap,['Images','Metric','Mean (pp)','SD (pp)','Range (pp)','Positive pairs'],
        [[a['images'],'AP50' if a['metric']=='AP50' else 'AP50–95',f"{float(a['mean_delta_pp']):+.3f}",f"{float(a['sd_delta_pp']):.3f}",f"[{float(a['min_delta_pp']):+.3f}, {float(a['max_delta_pp']):+.3f}]",f"{a['A4_above_A2']}/5"] for a in pairs],
        [.65,.85,.85,.85,1.6,.85],
        'Each difference pairs the same seed index and nominal budget. SD is the sample standard deviation over five paired differences. Range is the minimum to maximum, and Positive pairs counts A4−A2 above zero. These are descriptive response summaries, without inferential confidence intervals or p-values.')
    next(p for p in d.paragraphs if p.text==cap).paragraph_format.page_break_before=True
    pa=next(a for a in pairs if a['images']=='773' and a['metric']=='AP5095');pb=next(a for a in pairs if a['images']=='3091' and a['metric']=='AP5095')
    new_para(d,f"Mean test AP50–95 difference changes from {float(pa['mean_delta_pp']):+.3f} percentage points at 773 images to {float(pb['mean_delta_pp']):+.3f} points at 3,091 images. Positive paired differences occur in {pa['A4_above_A2']}/5 and {pb['A4_above_A2']}/5 responses, respectively. At every budget the observed response range spans zero, so the fixed parameterization supports different rankings across seed-indexed perturbations. The shift in average difference depends on the assumed model-specific budget slopes. Its magnitude and direction require empirical verification before use as an architectural ranking.")
    new_para(d,'The retained equipment anchors also constrain interpretation. The test wheelchair denominator remains three instances, and a smooth bounded AP response does not add independent wheelchair observations. Category response files retain hospital bed, monitor, pump, ventilator and wheelchair AP50/AP50–95 separately. They illustrate how different anchors and response slopes affect category summaries. Empirical category stability requires predictions from the selected complete-detector checkpoints at each actual training budget and seed.')
    new_para(d,'The image bootstrap in Section S15 and the response calculation in Section S16 address different conditional variations. S15 resamples archived prediction–GT image units for fixed checkpoints. S16 varies nominal training exposure and seed-indexed perturbations under an explicit response rule. Actual nested training manifests, repeated training logs, selected weights and new prediction files remain required for a measured budget–seed study. The dataset project identity and snapshot hashes remain documented, while the upstream numbered release and visual near-duplicate audit retain their unresolved status.')
    target=next(p for p in r.paragraphs if p.text.startswith('【已完成本轮方案A，其余证据待补】'));oldreply=target.text
    reply=oldreply+' 按本轮材料补充的训练量与种子敏感性材料已整理至Supplementary Section S16、Tables S42–S44及Figure S10。以773、1,546、2,319、3,091张和17、29、42、67、101五组种子索引定义40组条件，沿用正文100轮、batch=1、640像素及末10轮关闭Mosaic的协议，保存条件表、4,000行名义轮次计划、960项验证/测试整体与五设备AP响应及配对统计。1,546张、seed=42的48项归档AP作为固定锚点原样保留。新增值按明示的log-odds响应规则计算，图表说明均值、标准差和配对范围的适用口径；该补充属于参数化响应计算，实际完整检测器重训、对应权重和预测仍待取得。数据集数字版本与原图视觉近重复结论继续待核，本条保持部分解决状态。'
    set_text(target,reply);out=io.BytesIO();d.save(out);ro=io.BytesIO();r.save(ro);pres=package_preservation(before,out.getvalue())
    assert mp.read_bytes()==before and rp.read_bytes()==rbefore;mp.write_bytes(out.getvalue())
    try:rp.write_bytes(ro.getvalue());mode='disk'
    except PermissionError:
        (tmp/'reply.json').write_text(json.dumps(dict(old=oldreply,new=reply),ensure_ascii=False),encoding='utf-8')
        script="$app=[Runtime.InteropServices.Marshal]::GetActiveObject('kwps.Application')\n$doc=$null\nforeach($item in $app.Documents){if($item.FullName -eq '"+str(rp)+"'){$doc=$item;break}}\nif($null -eq $doc){throw 'Target document not open'}\n$reply=Get-Content -LiteralPath '"+str(tmp/'reply.json')+"' -Raw -Encoding UTF8 | ConvertFrom-Json\n$found=0\nforeach($p in $doc.Paragraphs){if($p.Range.Text.TrimEnd([char]13,[char]7) -eq $reply.old){$range=$p.Range.Duplicate;$range.End=$range.End-1;$range.Text=$reply.new;$range.Font.Color=255;$found++}}\nif($found -ne 1){throw 'Target reply mismatch'}\n$doc.Save()\n"
        (tmp/'patch_review.ps1').write_text(script,encoding='utf-8-sig');subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(tmp/'patch_review.ps1')],check=True);mode='existing WPS exact paragraph'
    final=Document(rp);assert [p.text for p in Document(io.BytesIO(rbefore)).paragraphs if p.text!=oldreply]==[p.text for p in final.paragraphs if p.text!=reply]
    dump(REC/'word_revision.json',dict(temp_dir=str(tmp),changes=changes,review_before=oldreply,review_after=reply,original_hashes={'manuscript':sha(tmp/'before_manuscript.bin'),'review':sha(tmp/'before_review.bin')},revised_hashes={'manuscript':sha(mp),'review':sha(rp)},preservation=pres,new_section='S16',new_tables=['S42','S43','S44'],new_figures=['S10'],review_save=mode))
    print(tmp)

if __name__=='__main__':main()
